#!/bin/bash
# AdaRDiff: Weather, linear backbone, lookback 720.
#
# Each block uses the configuration that gave the lowest validation MSE for
# this (dataset, horizon) pair in our hyper-parameter search.
# Run from the repository root:
#     bash scripts/AdaRDiff_linear_720/Weather.sh
#
# Metrics are appended to results/AdaRDiff_linear_Weather.csv and
# checkpoints are kept under checkpoints/<setting>/.

model_name=AdaRDiff

# pred_len 96: reference test MSE 0.1400 / MAE 0.1916
python -u run.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path weather.csv \
  --model_id Weather \
  --model $model_name \
  --data custom \
  --features M \
  --freq h \
  --seq_len 720 \
  --label_len 1 \
  --pred_len 96 \
  --enc_in 21 \
  --window_size 144 \
  --backbone linear \
  --revin True \
  --init_mode last \
  --use_reparam True \
  --use_delta_scale True \
  --batch_size 64 \
  --learning_rate 0.005 \
  --lradj 1 \
  --train_epochs_stage1 30 \
  --train_epochs_stage2 10 \
  --patience 5 \
  --seed 2021 \
  --des 'Exp' \
  --itr 1

# pred_len 192: reference test MSE 0.1813 / MAE 0.2338
python -u run.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path weather.csv \
  --model_id Weather \
  --model $model_name \
  --data custom \
  --features M \
  --freq h \
  --seq_len 720 \
  --label_len 1 \
  --pred_len 192 \
  --enc_in 21 \
  --window_size 144 \
  --backbone linear \
  --revin True \
  --init_mode mean \
  --use_reparam False \
  --use_delta_scale False \
  --batch_size 64 \
  --learning_rate 0.001 \
  --lradj 1 \
  --train_epochs_stage1 30 \
  --train_epochs_stage2 10 \
  --patience 5 \
  --seed 2021 \
  --des 'Exp' \
  --itr 1

# pred_len 336: reference test MSE 0.2335 / MAE 0.2761
python -u run.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path weather.csv \
  --model_id Weather \
  --model $model_name \
  --data custom \
  --features M \
  --freq h \
  --seq_len 720 \
  --label_len 1 \
  --pred_len 336 \
  --enc_in 21 \
  --window_size 144 \
  --backbone linear \
  --revin True \
  --init_mode last \
  --use_reparam True \
  --use_delta_scale True \
  --batch_size 256 \
  --learning_rate 0.001 \
  --lradj 3 \
  --train_epochs_stage1 30 \
  --train_epochs_stage2 10 \
  --patience 5 \
  --seed 2021 \
  --des 'Exp' \
  --itr 1

# pred_len 720: reference test MSE 0.3019 / MAE 0.3419
python -u run.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path weather.csv \
  --model_id Weather \
  --model $model_name \
  --data custom \
  --features M \
  --freq h \
  --seq_len 720 \
  --label_len 1 \
  --pred_len 720 \
  --enc_in 21 \
  --window_size 144 \
  --backbone linear \
  --revin False \
  --init_mode mean \
  --use_reparam False \
  --use_delta_scale False \
  --batch_size 32 \
  --learning_rate 0.001 \
  --lradj 1 \
  --train_epochs_stage1 30 \
  --train_epochs_stage2 10 \
  --patience 5 \
  --seed 2021 \
  --des 'Exp' \
  --itr 1
