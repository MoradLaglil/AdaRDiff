import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.optim import lr_scheduler

from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from models.AdaRDiff import AdaRDiff
from utils.metrics import metric
from utils.tools import EarlyStopping, adjust_learning_rate

# Two-stage training. Stage 1 supervises the residual predictor against the
# differenced ground truth; stage 2 fine-tunes the whole model end-to-end on the
# forecast loss, starting from the best stage-1 weights.
STAGE_RESIDUAL = 'residual'
STAGE_FORECAST = 'forecast'

STAGE_DIR = {
    STAGE_RESIDUAL: 'stage1_residual',
    STAGE_FORECAST: 'stage2_forecast',
}

RESULT_COLUMNS = [
    'timestamp', 'setting', 'model', 'dataset', 'backbone',
    'seq_len', 'pred_len', 'window_size', 'enc_in',
    'revin', 'init_mode', 'use_reparam', 'use_delta_scale',
    'learning_rate', 'batch_size', 'lradj', 'hidden_size',
    'epochs_stage1', 'epochs_stage2', 'patience', 'seed', 'itr',
    'mse', 'mae', 'rmse', 'mape', 'mspe',
    'val_mse', 'val_mae', 'train_time_sec', 'checkpoint_dir',
]


class Exp_Main(Exp_Basic):
    """Two-stage training / evaluation loop for AdaRDiff."""

    def __init__(self, args):
        super().__init__(args)

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _build_model(self):
        return AdaRDiff(
            seq_len=self.args.seq_len,
            pred_len=self.args.pred_len,
            window_size=self.args.window_size,
            channels=self.args.enc_in,
            revin=self.args.revin,
            init_mode=self.args.init_mode,
            use_reparam=self.args.use_reparam,
            use_delta_scale=self.args.use_delta_scale,
            backbone=self.args.backbone,
            hidden_size=self.args.hidden_size,
        ).float()

    def _get_data(self, flag):
        return data_provider(self.args, flag)

    def _select_optimizer(self):
        return optim.Adam(self.model.parameters(), lr=self.args.learning_rate)

    def _select_criterion(self):
        return nn.MSELoss()

    def _f_dim(self) -> int:
        return -1 if self.args.features == 'MS' else 0

    def _checkpoint_dir(self, setting: str, stage: str = None) -> str:
        path = os.path.join(self.args.checkpoints, setting)
        if stage is not None:
            path = os.path.join(path, STAGE_DIR[stage])
        os.makedirs(path, exist_ok=True)
        return path

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def vali(self, loader, criterion, stage):
        self.model.eval()
        f_dim = self._f_dim()
        total_loss = []

        with torch.no_grad():
            for batch_x, batch_y, _, _ in loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].float().to(self.device)

                if stage == STAGE_FORECAST:
                    outputs = self.model(batch_x, None, mode='forecast')
                    pred = outputs[:, :, f_dim:].detach().cpu()
                    true = batch_y.detach().cpu()
                else:
                    outputs, target_residuals = self.model(batch_x, batch_y, mode='residual')
                    pred = outputs.detach().cpu()
                    true = target_residuals.detach().cpu()

                total_loss.append(criterion(pred, true).item())

        self.model.train()
        return np.mean(total_loss)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def _train_epoch(self, train_loader, stage, optimizer, criterion, epoch, n_epochs, scheduler=None):
        self.model.train()
        f_dim = self._f_dim()
        train_steps = len(train_loader)
        train_loss = []
        iter_count = 0
        time_now = time.time()

        for i, (batch_x, batch_y, _, _) in enumerate(train_loader):
            iter_count += 1
            optimizer.zero_grad()

            batch_x = batch_x.float().to(self.device)
            batch_y = batch_y.float().to(self.device)[:, -self.args.pred_len:, f_dim:]

            if stage == STAGE_RESIDUAL:
                outputs, target_residuals = self.model(batch_x, batch_y, mode='residual')
                loss = criterion(outputs, target_residuals)
            else:
                outputs = self.model(batch_x, None, mode='forecast')
                loss = criterion(outputs[:, :, f_dim:], batch_y)

            train_loss.append(loss.item())

            if (i + 1) % 100 == 0:
                speed = (time.time() - time_now) / iter_count
                left_time = speed * ((n_epochs - epoch) * train_steps - i)
                print(f"\titers: {i + 1}, epoch: {epoch + 1} | loss: {loss.item():.7f}")
                print(f"\tspeed: {speed:.4f}s/iter; left time: {left_time:.4f}s")
                iter_count = 0
                time_now = time.time()

            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

        return np.mean(train_loss)

    def _run_stage(self, stage, n_epochs, train_loader, vali_loader, test_loader, path):
        """Train one stage for n_epochs, then reload its best checkpoint."""
        train_steps = len(train_loader)
        optimizer = self._select_optimizer()
        criterion = self._select_criterion()
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        scheduler = lr_scheduler.OneCycleLR(
            optimizer=optimizer,
            steps_per_epoch=train_steps,
            pct_start=self.args.pct_start,
            epochs=n_epochs,
            max_lr=self.args.learning_rate,
        )

        print(f">>>>>>> stage: {STAGE_DIR[stage]} ({n_epochs} epochs, checkpoints -> {path})")

        for epoch in range(n_epochs):
            print(f"\tLR: {optimizer.param_groups[0]['lr']:.2e}")
            epoch_start = time.time()

            active_scheduler = scheduler if self.args.lradj == 'TST' else None
            train_loss = self._train_epoch(train_loader, stage, optimizer, criterion,
                                           epoch, n_epochs, active_scheduler)
            vali_loss = self.vali(vali_loader, criterion, stage)
            test_loss = self.vali(test_loader, criterion, stage)

            print(f"Epoch: {epoch + 1} cost time: {time.time() - epoch_start:.2f}s")
            print(f"Epoch: {epoch + 1}, Steps: {train_steps} | Train Loss: {train_loss:.7f} "
                  f"Vali Loss: {vali_loss:.7f} Test Loss: {test_loss:.7f}")

            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            if self.args.lradj != 'TST':
                adjust_learning_rate(optimizer, scheduler, epoch + 1, self.args)

        self.model.load_state_dict(torch.load(os.path.join(path, 'checkpoint.pth')))

    def train(self, setting):
        """
        Stage 1 (residual supervision) then stage 2 (forecast fine-tuning).
        Stage 2 starts from the best stage-1 weights; its checkpoint is the final
        model. Setting --train_epochs_stage1 0 skips stage 1 (forecast-only ablation).
        Checkpoints are kept on disk under checkpoints/<setting>/.
        """
        _, train_loader = self._get_data('train')
        _, vali_loader = self._get_data('val')
        _, test_loader = self._get_data('test')

        start = time.time()

        if self.args.train_epochs_stage1 > 0:
            self._run_stage(STAGE_RESIDUAL, self.args.train_epochs_stage1,
                            train_loader, vali_loader, test_loader,
                            self._checkpoint_dir(setting, STAGE_RESIDUAL))
        else:
            print(">>>>>>> stage 1 skipped (--train_epochs_stage1 0)")

        self._run_stage(STAGE_FORECAST, self.args.train_epochs_stage2,
                        train_loader, vali_loader, test_loader,
                        self._checkpoint_dir(setting, STAGE_FORECAST))

        self.train_time = time.time() - start
        print(f">>>>>>> total training time: {self.train_time:.1f}s")
        return self.model

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _evaluate(self, flag):
        """Forecast MSE/MAE (and friends) on a split, in the scaled space."""
        _, loader = self._get_data(flag)
        f_dim = self._f_dim()
        preds, trues = [], []

        self.model.eval()
        with torch.no_grad():
            for batch_x, batch_y, _, _ in loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                outputs = self.model(batch_x, None, mode='forecast')
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:]

                preds.append(outputs.detach().cpu().numpy())
                trues.append(batch_y.detach().cpu().numpy())

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        mae, mse, rmse, mape, mspe, _, _ = metric(preds, trues)
        return dict(mse=mse, mae=mae, rmse=rmse, mape=mape, mspe=mspe)

    def test(self, setting, test=0):
        """Evaluate the stage-2 model on val and test, print and append one CSV row."""
        if test:
            ckpt = os.path.join(self._checkpoint_dir(setting, STAGE_FORECAST), 'checkpoint.pth')
            print(f'loading model: {ckpt}')
            self.model.load_state_dict(torch.load(ckpt, map_location=self.device))

        val_metrics = self._evaluate('val')
        test_metrics = self._evaluate('test')

        print(f"mse: {test_metrics['mse']}, mae: {test_metrics['mae']}")
        self._append_result_row(setting, test_metrics, val_metrics)
        return test_metrics['mse'], test_metrics['mae']

    # ------------------------------------------------------------------
    # Result logging
    # ------------------------------------------------------------------

    def _results_csv_path(self) -> str:
        """One CSV per dataset and backbone, e.g. results/AdaRDiff_linear_ETTh1.csv."""
        os.makedirs(self.args.results_dir, exist_ok=True)
        fname = f"{self.args.model}_{self.args.backbone}_{self.args.model_id}.csv"
        return os.path.join(self.args.results_dir, fname)

    def _append_result_row(self, setting, test_metrics, val_metrics):
        a = self.args
        row = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'setting': setting,
            'model': a.model,
            'dataset': a.model_id,
            'backbone': a.backbone,
            'seq_len': a.seq_len,
            'pred_len': a.pred_len,
            'window_size': a.window_size,
            'enc_in': a.enc_in,
            'revin': a.revin,
            'init_mode': a.init_mode,
            'use_reparam': a.use_reparam,
            'use_delta_scale': a.use_delta_scale,
            'learning_rate': a.learning_rate,
            'batch_size': a.batch_size,
            'lradj': a.lradj,
            'hidden_size': a.hidden_size if a.backbone == 'mlp' else '',
            'epochs_stage1': a.train_epochs_stage1,
            'epochs_stage2': a.train_epochs_stage2,
            'patience': a.patience,
            'seed': a.seed,
            'itr': getattr(a, 'current_itr', 0),
            'mse': round(float(test_metrics['mse']), 6),
            'mae': round(float(test_metrics['mae']), 6),
            'rmse': round(float(test_metrics['rmse']), 6),
            'mape': round(float(test_metrics['mape']), 6),
            'mspe': round(float(test_metrics['mspe']), 6),
            'val_mse': round(float(val_metrics['mse']), 6),
            'val_mae': round(float(val_metrics['mae']), 6),
            'train_time_sec': round(getattr(self, 'train_time', float('nan')), 1),
            'checkpoint_dir': self._checkpoint_dir(setting),
        }

        path = self._results_csv_path()
        write_header = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        print(f"results appended -> {path}")
