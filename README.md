<div align="center">

# AdaRDiff

### Learning to Difference: Adaptive Reversible Differencing (AdaRDiff) for Time Series Forecasting

Welcome! 👋 This is the official PyTorch implementation of **AdaRDiff**, a learnable and reversible differencing module for time series forecasting.

[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-1f6feb)](#citation)
[![arXiv](https://img.shields.io/badge/arXiv-2608.28134-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2608.28134)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-2ea44f)](LICENSE)

📄 **Paper:** [arXiv version](https://arxiv.org/abs/2608.28134) &nbsp;·&nbsp; 🏆 Published at **AAAI 2027**

</div>

<p align="center">
  <img src="assets/fig1_overview.png" width="82%" alt="AdaRDiff overview">
</p>
<p align="center"><sub>
<b>Figure 1.</b> (i) A learnable differencing operator turns the input into residuals, (ii) any forecasting backbone predicts the future residuals, (iii) the forecast is rebuilt autoregressively in the original space.
</sub></p>

---

Differencing is one of the oldest tricks in forecasting. Subtract a past value from the current one and trends or seasonal cycles disappear, leaving a residual that is much easier to predict. ARIMA and SARIMA are built on this idea, but the order and the seasonal period have to be picked by hand, which is probably why modern deep forecasters rarely use it.

**AdaRDiff makes differencing learnable.** For every channel it learns a set of weights over the last $`P`$ steps, subtracts that weighted past from the present, and lets a backbone forecast the much simpler residual. The operation is reversible, so the trend and seasonality that were removed are put back when the forecast is reconstructed. Everything is trained end to end.

### Why AdaRDiff?

- **Strong accuracy from tiny models.** With nothing more than a linear layer as backbone, AdaRDiff ranks first in 15 of the 32 MSE settings against 11 recent baselines.
- **Plug-and-play.** It wraps around any forecaster. In our experiments it improved 56 out of 64 backbone/dataset pairs, by up to **25.9%** for a linear model and **18.3%** for iTransformer.
- **Fast reconstruction.** The autoregressive recursion has a closed form (repeated squaring of a companion matrix plus two convolutions), so it runs in $`O(\log H)`$ parallel steps instead of $`H`$ sequential ones. That is up to **33.7× faster** than the naive loop.
- **You can read what it learned.** The differencing weights show which lags matter. Daily and weekly periods appear on their own, without being told.

## News

- 🎉 AdaRDiff has been accepted to **AAAI 2027**! Code and reproduction scripts are now public.

## How it works

Given a look-back window $`x_1, \dots, x_L`$ and a window size $`P`$, AdaRDiff learns weights $`\delta \in \mathbb{R}^P`$ (one set per channel) and computes residuals

```math
z_{t-1} \;=\; x_t \;-\; \sum_{j=1}^{P} \delta_j\, x_{t-j}, \qquad t = 2, \dots, L .
```

This covers the classical schemes as special cases: $`\delta_1 = 1`$ is first-order differencing, $`\delta_1 = 2, \delta_2 = -1`$ is second order, and $`\delta_\ell = 1`$ is seasonal differencing at lag $`\ell`$. Mixing lags lets a single operator remove a trend and a periodic component at the same time.

A backbone $`f_\theta`$ (linear or a two-layer MLP in this repo) maps past residuals to future ones, $`\hat{z} = f_\theta(z) \in \mathbb{R}^H`$, and the forecast is obtained by running the differencing backwards:

```math
\hat{x}_{L+k} \;=\; \hat{z}_k \;+\; \sum_{j=1}^{P} \delta_j\, \hat{x}_{L+k-j}, \qquad k = 1, \dots, H .
```

Running this loop step by step would be slow and impossible to parallelize over the horizon. Instead we write it as a convolution, $`\hat{x}_{L+k} = \big(h * (\hat{z} + c)\big)_k`$, where $`c`$ holds the initial-condition terms and $`h`$ is the linear recurrence sequence $`h_0 = 1,\ h_n = \sum_j \delta_j h_{n-j}`$. We compute $`h`$ by repeated squaring of the companion matrix (see `AdaRDiff.sequence_h` in [`models/AdaRDiff.py`](models/AdaRDiff.py)), which is fully differentiable in $`\delta`$.

**Two-phase training.** Our gradient analysis shows a tension between the differencing pathway and the reconstruction pathway. We therefore train in two phases:

| Phase         | Loss                                                     | What it does                                                             |
| ------------- | -------------------------------------------------------- | ------------------------------------------------------------------------ |
| 1 · residual | MSE between $`\hat{z}`$ and the differenced ground truth | learns the temporal structure without going through the reconstruction   |
| 2 · forecast | MSE on the reconstructed forecast $`\hat{x}`$            | fine-tunes everything end to end, starting from the best phase-1 weights |

Compared with single-phase training this lowers test MSE on all eight datasets, by 7.7% on average and by up to 25.6% on Electricity (Table 2 in the paper).

An optional $`\ell_1`$ reparameterization, $`\delta = \alpha\, \tilde{\delta} / \lVert \tilde{\delta} \rVert_1`$, separates the direction of the filter from its magnitude ($`\lVert \delta \rVert_1 = |\alpha|`$). Since $`\lVert \delta \rVert_1 \lt 1`$ guarantees a stable recursion, this makes stability directly controllable. It is enabled with `--use_reparam`, and `--use_delta_scale` learns $`\alpha`$ per channel.

## Results

### Main results

<p align="center">
  <img src="assets/table1_main_results.png" width="100%" alt="Table 1: main forecasting results">
</p>
<p align="center"><sub>
<b>Table 1.</b> Look-back L = 720, horizons H ∈ {96, 192, 336, 720}. Best results in red, second best in blue (underlined). Baseline numbers come from the TimeBase paper when available and are otherwise reproduced with the official code.
</sub></p>

A few things stand out:

- **AdaRDiff-Linear** has the most first places of any method, on both MSE (15) and MAE (11). The MLP version comes next on MSE (14). Between them, the two variants take most of the top spots.
- On **Solar**, the MLP backbone lowers MSE by 11 to 16% over the strongest baseline at every horizon. The weights pick up the short-range structure of photovoltaic data (Figure 4) and act like a learned low-order differencing.
- On **Traffic** (862 channels), AdaRDiff-MLP matches PatchTST with roughly 6.6% of its parameters and beats every other method.

All of this comes from a linear or MLP backbone. The gains come from the differencing operator, not from a bigger model.

### Plug-and-play on eight backbones

<p align="center">
  <img src="assets/table3_plug_and_play.png" width="72%" alt="Table 3: AdaRDiff as a plug-and-play module">
</p>
<p align="center"><sub>
<b>Table 3.</b> MSE of each backbone with and without AdaRDiff, averaged over horizons at L = 336. <b>Promotion</b> is the relative MSE reduction (red = regression).
</sub></p>

AdaRDiff improves **56 of the 64** backbone/dataset pairs, and no regression is larger than 3.5%.

- The largest gains are on backbones with no built-in temporal structure: plain Linear and MLP improve by up to 25.9% (Linear on ETTh2).
- Models that already decompose the series still benefit, because each of them handles only one fixed kind of structure. SparseTSF gains 11.8% and MixLinear 10.5% on Weather.
- iTransformer, which models cross-variate correlations rather than per-series dynamics, gets the per-channel temporal component it was missing: **+18.3%** on Electricity and **+17.1%** on Traffic.

### Efficiency

<p align="center">
  <img src="assets/fig3_efficiency.png" width="100%" alt="Figure 3: efficiency">
</p>
<p align="center"><sub>
<b>Figure 3.</b> (a) Parameters, MACs per sample, peak GPU memory and epoch time on Electricity (L = H = 720, batch size 12). (b) Speedup of the closed-form reconstruction over the naive sequential one, as a function of the horizon H.
</sub></p>

AdaRDiff-Linear has 572K parameters in total, about the same as CycleNet and far fewer than PatchTST (8.7M). Its epoch time of 37.6 s is in line with the lightweight linear models. The MAC count and memory are higher, because building $`h`$ costs $`O(CP^3 \log H)`$. In practice the parallel $`O(\log H)`$ formulation runs fast on GPU, and the cost can be tuned through $`P`$. On Electricity, going from $`P = 168`$ to $`P = 48`$ cuts the reconstruction cost about 43× for only 2.9% more error. The speedup over the naive loop grows with the horizon, reaching 33.7× at H = 1000.

### What does AdaRDiff learn?

<p align="center">
  <img src="assets/fig4_learned_weights.png" width="78%" alt="Figure 4: learned differencing weights">
</p>
<p align="center"><sub>
<b>Figure 4.</b> Learned weights δ<sub>k</sub> across lags (L = 336, H = 96, P = 200, δ initialized to zero). Mean over channels, shaded band = ± one standard deviation.
</sub></p>

The weights are learned from data alone, yet they match the known periods of each dataset:

- **ETTh1** shows sharp peaks at the daily period (24), plus a large weight on lag 1 that decays quickly, meaning a strong dependence on the previous hour.
- **Electricity** and **Traffic** peak at both the daily (24) and weekly (168) periods.
- **Solar** puts most of its weight on the most recent lags, with a small bump at the daily period (144 steps of 10 minutes).
- On a **synthetic linear trend** with no seasonality, the weights are almost flat ($`\delta_k \approx 1/P`$). AdaRDiff then subtracts a moving average of the recent past, which removes the trend and averages out the noise.

## Getting started

### Installation

```bash
git clone https://github.com/MoradLaglil/AdaRDiff.git
cd AdaRDiff
pip install -r requirements.txt
```

The only dependencies are PyTorch, NumPy, pandas and scikit-learn. We tested with Python 3.12, PyTorch 2.5, NumPy 2.2 and pandas 2.2. All paper experiments ran on a single NVIDIA H100 (80 GB).

### Data

Download the benchmark files from [Google Drive](https://drive.google.com/file/d/1bNbw1y8VYp-8pkRTqbjoW-TA-G8T0EQf/view) and put them directly in `dataset/`, with no sub-folders:

```
dataset/
├── ETTh1.csv   ETTh2.csv   ETTm1.csv   ETTm2.csv
├── weather.csv   Electricity.csv   traffic.csv
└── solar_AL.txt
```

### Reproducing Table 1

There is one script per dataset and backbone. Each script runs the four horizons with the tuned hyper-parameters at L = 720:

```bash
bash scripts/AdaRDiff_linear_720/ETTh1.sh     # AdaRDiff-Linear on ETTh1
bash scripts/AdaRDiff_mlp_720/Weather.sh      # AdaRDiff-MLP on Weather

bash scripts/AdaRDiff_linear_720/run_all.sh   # all eight datasets, linear backbone
bash scripts/AdaRDiff_mlp_720/run_all.sh      # all eight datasets, MLP backbone
```

Each block in a script has a comment with the reference test MSE/MAE, so you can check your run against it.

### Running a single experiment

```bash
python -u run.py \
  --data ETTh1 --data_path ETTh1.csv --model_id ETTh1 --enc_in 7 \
  --seq_len 720 --pred_len 96 \
  --window_size 96 --backbone linear --init_mode last \
  --train_epochs_stage1 30 --train_epochs_stage2 10 \
  --batch_size 256 --learning_rate 0.001 --lradj 3
```

<details>
<summary><b>Main arguments</b></summary>

| Argument                  | Description                                                                                                    |
| ------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `--window_size`         | Number of lags $`P`$ in the differencing filter (usually the dominant period).                                 |
| `--backbone`            | Residual predictor: `linear` or `mlp`.                                                                     |
| `--hidden_size`         | Hidden width of the MLP backbone.                                                                              |
| `--init_mode`           | Initialization of $`\delta`$: `zeros`, `mean` ($`1/P`$ everywhere) or `last` (first-order differencing). |
| `--revin`               | Reversible instance normalization on the input window.                                                         |
| `--use_reparam`         | $`\ell_1`$-normalize $`\delta`$ per channel.                                                                   |
| `--use_delta_scale`     | Learnable per-channel gain $`\alpha`$ on top of the normalized filter (needs `--use_reparam`).               |
| `--train_epochs_stage1` | Epochs of phase 1 (residual loss). `0` skips it, which gives the single-phase ablation.                      |
| `--train_epochs_stage2` | Epochs of phase 2 (forecast loss).                                                                             |
| `--lradj`               | Learning-rate schedule (`0`, `1`, `3`, `5`, `7`, `10`, `type2`, `TST`).                        |
| `--is_training 0`       | Skip training and evaluate the saved phase-2 checkpoint.                                                       |

Run `python run.py --help` for the full list.

</details>

### Outputs

- **Metrics** are appended, one row per run, to `results/AdaRDiff_<backbone>_<dataset>.csv`. Each row has the full configuration, test MSE/MAE/RMSE/MAPE/MSPE, validation MSE/MAE, training time and the checkpoint folder.
- **Checkpoints** are kept in `checkpoints/<setting>/stage1_residual/` and `checkpoints/<setting>/stage2_forecast/`. The phase-2 model is the one that gets evaluated.

### Using AdaRDiff in your own code

```python
import torch
from models.AdaRDiff import AdaRDiff

model = AdaRDiff(seq_len=720, pred_len=96, window_size=24, channels=7, backbone="linear")

x = torch.randn(32, 720, 7)                  # [batch, look-back, channels]
y = torch.randn(32, 96, 7)                   # [batch, horizon, channels]

y_hat = model(x)                             # forecast, [32, 96, 7]
z_hat, z_true = model(x, y, mode="residual") # phase-1 prediction and target
delta = model.deltas                         # learned weights, [channels, P]
```

To use a different backbone, replace `model.backbone` with any module that maps residuals of shape `[B, C, L-1]` to `[B, C, H]`.

## Repository structure

```
.
├── run.py                   # command-line entry point
├── models/AdaRDiff.py       # differencing, Sequence-h and closed-form reconstruction
├── exp/exp_main.py          # two-phase training, evaluation and result logging
├── data_provider/           # dataset loaders (ETT, custom CSV, Solar, PEMS)
├── utils/                   # metrics, LR schedules, early stopping
├── scripts/
│   ├── AdaRDiff_linear_720/ # Table 1, linear backbone
│   └── AdaRDiff_mlp_720/    # Table 1, MLP backbone
├── assets/                  # figures used in this README
└── dataset/                 # put the data here
```

## Citation

If AdaRDiff is useful for your work, please cite our paper:

```bibtex
@inproceedings{laglil2027adardiff,
  title     = {Learning to Difference: Adaptive Reversible Differencing ({AdaRDiff}) for Time Series Forecasting},
  author    = {Laglil, Morad and Hlal, Younes and El Hadari, Marouane and Devijver, Emilie and Gaussier, Eric},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgements

The data pipeline and training loop build on the excellent open-source work of
[Informer](https://github.com/zhouhaoyi/Informer2020),
[Autoformer](https://github.com/thuml/Autoformer),
[Time-Series-Library](https://github.com/thuml/Time-Series-Library),
[DLinear](https://github.com/cure-lab/LTSF-Linear),
[PatchTST](https://github.com/yuqinie98/PatchTST) and
[iTransformer](https://github.com/thuml/iTransformer).
We thank their authors for releasing their code.

## License

This project is released under the [Apache License 2.0](LICENSE).

## Contact

Questions, bug reports and ideas are welcome. Please open an issue, or write to Morad Laglil at [morad.laglil@univ-grenoble-alpes.fr](mailto:morad.laglil@univ-grenoble-alpes.fr).
