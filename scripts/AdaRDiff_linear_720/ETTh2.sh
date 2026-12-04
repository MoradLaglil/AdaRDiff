#!/bin/bash
# AdaRDiff: ETTh2, linear backbone, lookback 720.
#
# Each block uses the configuration that gave the lowest validation MSE for
# this (dataset, horizon) pair in our hyper-parameter search.
# Run from the repository root:
#     bash scripts/AdaRDiff_linear_720/ETTh2.sh
#
# Metrics are appended to results/AdaRDiff_linear_ETTh2.csv and
# checkpoints are kept under checkpoints/<setting>/.

model_name=AdaRDiff

# pred_len 96: reference test MSE 0.2683 / MAE 0.3328
python -u run.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path ETTh2.csv \
  --model_id ETTh2 \
  --model $model_name \
  --data ETTh2 \
  --features M \
  --freq h \
  --seq_len 720 \
  --label_len 1 \
  --pred_len 96 \
  --enc_in 7 \
  --window_size 24 \
  --backbone linear \
  --revin True \
  --init_mode last \
  --use_reparam True \
  --use_delta_scale True \
  --batch_size 256 \
  --learning_rate 0.002 \
  --lradj 1 \
  --train_epochs_stage1 30 \
  --train_epochs_stage2 10 \
  --patience 5 \
  --seed 2021 \
  --des 'Exp' \
  --itr 1

# pred_len 192: reference test MSE 0.3296 / MAE 0.3737
python -u run.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path ETTh2.csv \
  --model_id ETTh2 \
  --model $model_name \
  --data ETTh2 \
  --features M \
  --freq h \
  --seq_len 720 \
  --label_len 1 \
  --pred_len 192 \
  --enc_in 7 \
  --window_size 24 \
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

# pred_len 336: reference test MSE 0.3523 / MAE 0.3989
python -u run.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path ETTh2.csv \
  --model_id ETTh2 \
  --model $model_name \
  --data ETTh2 \
  --features M \
  --freq h \
  --seq_len 720 \
  --label_len 1 \
  --pred_len 336 \
  --enc_in 7 \
  --window_size 96 \
  --backbone linear \
  --revin True \
  --init_mode last \
  --use_reparam False \
  --use_delta_scale False \
  --batch_size 256 \
  --learning_rate 0.001 \
  --lradj 3 \
  --train_epochs_stage1 30 \
  --train_epochs_stage2 10 \
  --patience 5 \
  --seed 2021 \
  --des 'Exp' \
  --itr 1

# pred_len 720: reference test MSE 0.3784 / MAE 0.4245
python -u run.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path ETTh2.csv \
  --model_id ETTh2 \
  --model $model_name \
  --data ETTh2 \
  --features M \
  --freq h \
  --seq_len 720 \
  --label_len 1 \
  --pred_len 720 \
  --enc_in 7 \
  --window_size 24 \
  --backbone linear \
  --revin True \
  --init_mode zeros \
  --use_reparam False \
  --use_delta_scale False \
  --batch_size 32 \
  --learning_rate 0.01 \
  --lradj 1 \
  --train_epochs_stage1 30 \
  --train_epochs_stage2 10 \
  --patience 5 \
  --seed 2021 \
  --des 'Exp' \
  --itr 1
