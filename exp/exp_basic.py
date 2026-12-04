import os

import torch


class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        raise NotImplementedError

    def _acquire_device(self):
        if self.args.use_gpu:
            if "CUDA_VISIBLE_DEVICES" not in os.environ:
                os.environ["CUDA_VISIBLE_DEVICES"] = (
                    str(self.args.gpu) if not self.args.use_multi_gpu else self.args.devices
                )
            device = torch.device(f'cuda:{self.args.gpu}')
            print('Use GPU: cuda:{} (CUDA_VISIBLE_DEVICES={})'.format(
                self.args.gpu, os.environ.get("CUDA_VISIBLE_DEVICES", "")))
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _get_data(self, flag):
        raise NotImplementedError

    def vali(self, *args, **kwargs):
        raise NotImplementedError

    def train(self, setting):
        raise NotImplementedError

    def test(self, setting):
        raise NotImplementedError
