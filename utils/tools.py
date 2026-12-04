import numpy as np
import torch


def adjust_learning_rate(optimizer, scheduler, epoch, args):
    """Learning-rate schedules. 'TST' defers to the OneCycleLR scheduler; the
    numeric schedules hold the base LR for k epochs then decay geometrically."""
    if args.lradj == '1':
        lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch - 1) // 1))}
    elif args.lradj == 'type2':
        lr_adjust = {2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6, 10: 5e-7, 15: 1e-7, 20: 5e-8}
    elif args.lradj == '3':
        lr_adjust = {epoch: args.learning_rate if epoch < 3 else args.learning_rate * (0.8 ** ((epoch - 3) // 1))}
    elif args.lradj == '5':
        lr_adjust = {epoch: args.learning_rate if epoch < 5 else args.learning_rate * (0.8 ** ((epoch - 5) // 1))}
    elif args.lradj == '7':
        lr_adjust = {epoch: args.learning_rate if epoch < 7 else args.learning_rate * (0.8 ** ((epoch - 7) // 1))}
    elif args.lradj == '10':
        lr_adjust = {epoch: args.learning_rate if epoch < 10 else args.learning_rate * (0.8 ** ((epoch - 10) // 1))}
    elif args.lradj == '0':
        lr_adjust = {epoch: args.learning_rate}
    elif args.lradj == 'TST':
        lr_adjust = {epoch: scheduler.get_last_lr()[0]}
    else:
        raise ValueError(f"Unknown lradj '{args.lradj}'.")

    if epoch in lr_adjust:
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr


class EarlyStopping:
    """Track validation loss, checkpoint the best model, stop after `patience`
    epochs without improvement."""

    def __init__(self, patience=7, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta

    def __call__(self, val_loss, model, path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), path + '/' + 'checkpoint.pth')
        self.val_loss_min = val_loss


class StandardScaler:
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return (data * self.std) + self.mean
