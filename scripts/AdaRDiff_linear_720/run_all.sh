#!/bin/bash
# Run every linear-backbone dataset script in sequence.
# Usage (from the repo root): bash scripts/AdaRDiff_linear_720/run_all.sh
set -e

bash scripts/AdaRDiff_linear_720/ETTh1.sh
bash scripts/AdaRDiff_linear_720/ETTh2.sh
bash scripts/AdaRDiff_linear_720/ETTm1.sh
bash scripts/AdaRDiff_linear_720/ETTm2.sh
bash scripts/AdaRDiff_linear_720/Weather.sh
bash scripts/AdaRDiff_linear_720/Electricity.sh
bash scripts/AdaRDiff_linear_720/Traffic.sh
bash scripts/AdaRDiff_linear_720/Solar.sh
