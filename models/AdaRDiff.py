"""
AdaRDiff: Adaptive Reversible Differencing for long-term time series forecasting.

The model learns a per-channel differencing filter delta in R^{C x W} and predicts
the residual left after that filter has been applied to the past. The forecast is
the autoregressive recursion driven by those residuals, evaluated in closed form.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaRDiff(nn.Module):
    """
    Adaptive Reversible Differencing model.

    Notation (the code uses W for the window size, written P in the paper):
        delta   in R^{C x W}   per-channel differencing filter, delta[c, k] = delta_{k+1}
        r_t                     residual at step t (z in the paper): x_t - sum_k delta_k x_{t-k}
        h(delta, H)             impulse response of the AR recursion over horizon H, Eq. (4)

    Args:
        seq_len:          Input (lookback) length L.
        pred_len:         Forecast horizon H.
        window_size:      Number of taps W of the differencing filter (P in the paper).
        channels:         Number of variates C.
        revin:            Reversible instance normalisation on the input window.
        init_mode:        Filter init: 'zeros', 'mean' (uniform 1/W) or 'last' (lag-1 identity).
        use_reparam:      Constrain the filter to |delta|_1 = 1 per channel.
        use_delta_scale:  Learnable per-channel scale on top of the reparameterised filter.
        backbone:         Residual predictor, 'linear' or 'mlp'.
        hidden_size:      Hidden width of the MLP backbone.
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        window_size: int,
        channels: int = 1,
        revin: bool = False,
        init_mode: str = 'zeros',
        use_reparam: bool = False,
        use_delta_scale: bool = False,
        backbone: str = 'linear',
        hidden_size: int = 512,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        if window_size > seq_len:
            print(f"[AdaRDiff] window_size ({window_size}) > seq_len ({seq_len}); clamping to seq_len - 1.")
            window_size = seq_len - 1
        self.window_size = window_size
        self.channels = channels
        self.revin = revin
        self.init_mode = init_mode
        self.use_reparam = use_reparam
        self.use_delta_scale = use_delta_scale
        self.backbone_type = backbone
        self.hidden_size = hidden_size

        # ---- differencing filter ------------------------------------------------
        if init_mode == 'zeros':
            init = torch.zeros(channels, window_size)
        elif init_mode == 'mean':
            init = torch.ones(channels, window_size) / window_size
        elif init_mode == 'last':
            init = torch.zeros(channels, window_size)
            init[:, 0] = 1.0
        else:
            raise ValueError(f"Unknown init_mode '{init_mode}'. Choose from 'zeros', 'mean', 'last'.")

        self.raw_deltas = nn.Parameter(init)
        self.delta_scale = nn.Parameter(torch.ones(channels, 1)) if use_delta_scale else None

        # ---- residual predictor -------------------------------------------------
        assert backbone in ('linear', 'mlp'), "backbone must be 'linear' or 'mlp'"
        if backbone == 'linear':
            self.backbone = nn.Linear(seq_len - 1, pred_len)
        else:
            self.backbone = nn.Sequential(
                nn.Linear(seq_len - 1, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, pred_len),
            )

    # ------------------------------------------------------------------
    # Differencing filter
    # ------------------------------------------------------------------

    @property
    def deltas(self) -> torch.Tensor:
        """Effective filter delta. deltas[c, k] is the coefficient of lag k+1."""
        if self.use_reparam:
            normed = self.raw_deltas / (self.raw_deltas.abs().sum(dim=1, keepdim=True) + 1e-8)
            return self.delta_scale * normed if self.delta_scale is not None else normed
        return self.raw_deltas

    @property
    def conv_kernel(self) -> torch.Tensor:
        """Filter reversed into conv1d layout, so a depthwise conv over a
        chronologically ordered window computes sum_k delta_k x_{t-k}. [C, 1, W]"""
        return self.deltas.flip(-1).unsqueeze(1)

    # ------------------------------------------------------------------
    # Instance normalisation
    # ------------------------------------------------------------------

    def _apply_revin(self, x_enc: torch.Tensor):
        """Normalise x_enc channel-wise. x_enc: [B, C, T] -> (normalised, mean, std)."""
        mean = x_enc.mean(dim=2, keepdim=True)
        std = torch.sqrt(x_enc.var(dim=2, keepdim=True, unbiased=False) + 1e-5)
        return (x_enc - mean) / std, mean, std

    def _revin_inverse(self, forecast: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        """Undo the normalisation. forecast: [B, H, C]; mean/std: [B, C, 1]."""
        assert mean is not None and std is not None, "RevIN statistics missing."
        return forecast * std.permute(0, 2, 1) + mean.permute(0, 2, 1)

    # ------------------------------------------------------------------
    # Residuals
    # ------------------------------------------------------------------

    def get_residual(self, x_enc: torch.Tensor):
        """
        Residuals of the input window under the differencing filter.

        x_enc: [B, C, T] -> (residuals [B, C, T-1], filtered past [B, C, T-1])
        """
        x_padded = F.pad(x_enc, (self.window_size - 1, 0), mode='replicate')
        weighted_past = F.conv1d(x_padded, self.conv_kernel, groups=self.channels)[:, :, :-1]
        return x_enc[:, :, 1:] - weighted_past, weighted_past

    def transform_ground_truth(self, x_enc: torch.Tensor, y_enc: torch.Tensor) -> torch.Tensor:
        """
        Target residuals: apply the differencing filter to the ground-truth horizon,
        using the tail of the lookback as left context.

        x_enc: [B, C, T], y_enc: [B, C, H] -> [B, C, H]
        """
        x_context = x_enc[:, :, -self.window_size:]
        y_combined = torch.cat([x_context, y_enc], dim=2)                                  # [B, C, W+H]
        target_weighted = F.conv1d(y_combined, self.conv_kernel, groups=self.channels)[:, :, :-1]
        return y_enc - target_weighted

    # ------------------------------------------------------------------
    # Sequence-h(delta, H) by repeated squaring
    # ------------------------------------------------------------------

    def sequence_h(self, H: int) -> torch.Tensor:
        r"""
        Returns sequence h in R^{C x H} of the differencing recursion,

            h[c, 0] = 1,
            h[c, n] = sum_{j=1}^{min(n, W)} delta[c, j-1] * h[c, n-j],

        i.e. the coefficients with which past residuals propagate into the forecast.

        Written as a companion-matrix recursion, h_n is the first component of
        s_n = F^n s_0 with

            F[c] = [ delta[c, 0]  delta[c, 1]  ...  delta[c, W-1] ]
                   [     1            0        ...       0        ]
                   [     .            .                  .        ]
                   [     0           ...        1        0        ]

        and s_0 = e_1. Rather than unrolling H products, we build the whole state
        sequence by doubling: given s_0..s_{m-1} and F^m, one batched matmul yields
        s_m..s_{2m-1}, and F^{2m} = (F^m)^2. This costs O(log H) matmul launches
        instead of O(H) sequential steps, is independent of the batch size, and is
        differentiable end-to-end in delta.
        """
        C, W = self.channels, self.window_size
        device, dtype = self.deltas.device, self.deltas.dtype

        # Companion matrix F: first row is the filter, sub-diagonal shifts the state.
        F_comp = torch.zeros(C, W, W, device=device, dtype=dtype)
        F_comp[:, 0, :] = self.deltas
        if W > 1:
            idx = torch.arange(W - 1, device=device)
            F_comp[:, idx + 1, idx] = 1.0

        # s_0 = (h_0, h_{-1}, ..., h_{-W+1}) = e_1
        s0 = torch.zeros(C, W, 1, device=device, dtype=dtype)
        s0[:, 0, 0] = 1.0

        S = s0.unsqueeze(1)          # [C, 1, W, 1], states built so far
        F_pow = F_comp               # F^{|S|}
        cur_len = 1
        while cur_len < H:
            new_S = torch.einsum('cij,cljk->clik', F_pow, S)   # s_{m..2m-1}
            S = torch.cat([S, new_S], dim=1)
            cur_len *= 2
            if cur_len < H:
                F_pow = F_pow @ F_pow                          # repeated squaring

        return S[:, :H, 0, 0]        # [C, H], first component of each state

    def _initial_condition_response(self, x_enc: torch.Tensor) -> torch.Tensor:
        """
        Contribution of the last W observed values to each forecast step:
        slide the filter over the lookback tail, zero-padded to the horizon.

        x_enc: [B, C, T] -> [B, C, H]
        """
        W, H = self.window_size, self.pred_len
        u = x_enc[:, :, -W:]
        u_padded = F.pad(u, (0, H - 1))
        return F.conv1d(u_padded, self.conv_kernel, groups=self.channels)

    # ------------------------------------------------------------------
    # Forecast reconstruction
    # ------------------------------------------------------------------

    def get_forecast(self, x_enc: torch.Tensor, pred_residuals: torch.Tensor) -> torch.Tensor:
        """
        Closed-form forecast: the AR recursion solved as h * input.

            forecast = h(delta, H) * (predicted residuals + initial-condition response)

        with * a causal convolution. 

        x_enc: [B, C, T], pred_residuals: [B, C, H] -> [B, H, C]
        """
        H = self.pred_len

        h = self.sequence_h(H)                                # [C, H]
        c = self._initial_condition_response(x_enc)           # [B, C, H]

        r_tilde = pred_residuals[:, :, :H] + c
        h_kernel = h.flip(-1).unsqueeze(1)
        r_padded = F.pad(r_tilde, (H - 1, 0))
        forecast = F.conv1d(r_padded, h_kernel, groups=self.channels)

        return forecast.permute(0, 2, 1)                      # [B, H, C]


    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor, y: torch.Tensor = None, mode: str = 'forecast'):
        """
        Args:
            x:    [B, seq_len, C]
            y:    [B, pred_len, C], required when mode='residual'
            mode: 'forecast' returns the forecast [B, pred_len, C]
                  'residual' returns (predicted residuals, target residuals),
                               both [B, pred_len, C]
        """
        B, T, C = x.shape
        assert T == self.seq_len, f"Input length {T} != model seq_len {self.seq_len}"
        assert C == self.channels, f"Input channels {C} != model channels {self.channels}"

        x_enc = x.permute(0, 2, 1)                                    # [B, C, T]
        y_enc = y.permute(0, 2, 1) if y is not None else None         # [B, C, H]

        mean = std = None
        if self.revin:
            x_enc, mean, std = self._apply_revin(x_enc)

        past_residuals, _ = self.get_residual(x_enc)                  # [B, C, T-1]
        pred_residuals = self.backbone(past_residuals)                # [B, C, H]

        if mode == 'forecast':
            forecast = self.get_forecast(x_enc, pred_residuals)       # [B, H, C]
            if self.revin:
                forecast = self._revin_inverse(forecast, mean, std)
            return forecast

        elif mode == 'residual':
            assert y_enc is not None, "y must be provided in mode='residual'"
            if self.revin:
                y_enc = (y_enc - mean) / std                          # input statistics
            target_residuals = self.transform_ground_truth(x_enc, y_enc)
            return pred_residuals.permute(0, 2, 1), target_residuals.permute(0, 2, 1)

        raise ValueError(f"Unknown mode '{mode}'. Choose 'forecast' or 'residual'.")

    
