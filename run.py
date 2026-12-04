import argparse
import random

import numpy as np
import torch

from exp.exp_main import Exp_Main


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('true', 't', '1', 'yes', 'y'):
        return True
    if v.lower() in ('false', 'f', '0', 'no', 'n'):
        return False
    raise argparse.ArgumentTypeError(f'Boolean value expected, got {v!r}')


def build_setting(args, itr):
    """Human-readable run id; also the checkpoint sub-directory name."""
    return (
        '{}_{}_{}_{}_sl{}_pl{}_ws{}_revin{}_init{}_rep{}_scale{}_lr{}_bs{}_lradj{}{}_ep{}-{}_seed{}_{}'.format(
            args.model_id,
            args.model,
            args.backbone,
            args.data,
            args.seq_len,
            args.pred_len,
            args.window_size,
            int(args.revin),
            args.init_mode,
            int(args.use_reparam),
            int(args.use_delta_scale),
            args.learning_rate,
            args.batch_size,
            args.lradj,
            f'_h{args.hidden_size}' if args.backbone == 'mlp' else '',
            args.train_epochs_stage1,
            args.train_epochs_stage2,
            args.seed,
            itr,
        )
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='AdaRDiff: Adaptive Reversible Differencing for time series forecasting')

    # basic config
    parser.add_argument('--is_training', type=int, default=1, help='1: train then test, 0: test only')
    parser.add_argument('--model_id', type=str, default='ETTh1', help='dataset / run identifier')
    parser.add_argument('--model', type=str, default='AdaRDiff', help='model name')
    parser.add_argument('--seed', type=int, default=2021, help='random seed')

    # data loader
    parser.add_argument('--data', type=str, default='ETTh1',
                        help='dataset loader, options: [ETTh1, ETTh2, ETTm1, ETTm2, custom, Solar, PEMS]')
    parser.add_argument('--root_path', type=str, default='./dataset/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, '
                             'S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s, t, h, d, b, w, m]')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')
    parser.add_argument('--results_dir', type=str, default='./results/', help='where per-dataset result CSVs are written')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=720, help='input (lookback) sequence length')
    parser.add_argument('--label_len', type=int, default=1, help='start token length (unused by AdaRDiff, kept for the loader)')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--enc_in', type=int, default=7, help='number of variates (channels)')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')

    # AdaRDiff
    parser.add_argument('--window_size', type=int, default=24,
                        help='number of taps W of the differencing filter (typically the seasonal period)')
    parser.add_argument('--backbone', type=str, default='linear', choices=['linear', 'mlp'],
                        help='residual predictor head')
    parser.add_argument('--hidden_size', type=int, default=512, help='hidden width of the MLP backbone')
    parser.add_argument('--revin', type=str2bool, nargs='?', const=True, default=False,
                        help='reversible instance normalisation')
    parser.add_argument('--init_mode', type=str, default='zeros', choices=['zeros', 'mean', 'last'],
                        help="differencing filter init: 'zeros', 'mean' (uniform 1/W), 'last' (lag-1 identity)")
    parser.add_argument('--use_reparam', type=str2bool, nargs='?', const=True, default=False,
                        help='constrain the filter to |delta|_1 = 1 per channel')
    parser.add_argument('--use_delta_scale', type=str2bool, nargs='?', const=True, default=False,
                        help='learnable per-channel scale on the reparameterised filter (requires --use_reparam)')

    # optimization
    parser.add_argument('--num_workers', type=int, default=4, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='number of repeated runs')
    parser.add_argument('--train_epochs_stage1', type=int, default=30,
                        help='stage 1 (residual supervision) epochs; 0 skips stage 1')
    parser.add_argument('--train_epochs_stage2', type=int, default=10,
                        help='stage 2 (forecast fine-tuning) epochs')
    parser.add_argument('--batch_size', type=int, default=256, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=5, help='early stopping patience (per stage)')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='optimizer learning rate')
    parser.add_argument('--lradj', type=str, default='3',
                        help="learning rate schedule, options:['0','1','3','5','7','10','type2','TST']")
    parser.add_argument('--pct_start', type=float, default=0.3, help='OneCycleLR warmup fraction (used when lradj=TST)')
    parser.add_argument('--des', type=str, default='Exp', help='exp description')
    parser.add_argument('--loss', type=str, default='MSE', help='loss function')

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multiple gpus')

    args = parser.parse_args()
    args.use_gpu = torch.cuda.is_available() and args.use_gpu

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        args.device_ids = [int(id_) for id_ in args.devices.split(',')]
        args.gpu = args.device_ids[0]

    if args.use_delta_scale and not args.use_reparam:
        parser.error('--use_delta_scale requires --use_reparam (the scale multiplies the L1-normalised filter).')

    print('Args in experiment:')
    print(args)

    Exp = Exp_Main

    if args.is_training:
        for ii in range(args.itr):
            # Seed per repetition so --itr > 1 gives genuinely different runs.
            seed = args.seed + ii
            random.seed(seed)
            torch.manual_seed(seed)
            np.random.seed(seed)
            torch.cuda.manual_seed_all(seed)

            args.current_itr = ii
            setting = build_setting(args, ii)

            exp = Exp(args)
            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting)

            del exp
            torch.cuda.empty_cache()
    else:
        ii = 0
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

        args.current_itr = ii
        setting = build_setting(args, ii)

        exp = Exp(args)
        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)
        torch.cuda.empty_cache()
