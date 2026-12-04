#!/bin/bash
# Run every mlp-backbone dataset script in sequence.
# Usage (from the repo root): bash scripts/AdaRDiff_mlp_720/run_all.sh
set -e

bash scripts/AdaRDiff_mlp_720/ETTh1.sh
bash scripts/AdaRDiff_mlp_720/ETTh2.sh
bash scripts/AdaRDiff_mlp_720/ETTm1.sh
bash scripts/AdaRDiff_mlp_720/ETTm2.sh
bash scripts/AdaRDiff_mlp_720/Weather.sh
bash scripts/AdaRDiff_mlp_720/Electricity.sh
bash scripts/AdaRDiff_mlp_720/Traffic.sh
bash scripts/AdaRDiff_mlp_720/Solar.sh
