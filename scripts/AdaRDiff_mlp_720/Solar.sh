#!/bin/bash
# AdaRDiff: Solar, mlp backbone, lookback 720.
#
# Each block uses the configuration that gave the lowest validation MSE for
# this (dataset, horizon) pair in our hyper-parameter search.
# Run from the repository root:
#     bash scripts/AdaRDiff_mlp_720/Solar.sh
#
# Metrics are appended to results/AdaRDiff_mlp_Solar.csv and
# checkpoints are kept under checkpoints/<setting>/.

model_name=AdaRDiff

# pred_len 96: reference test MSE 0.1617 / MAE 0.2172
python -u run.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path solar_AL.txt \
  --model_id Solar \
  --model $model_name \
  --data Solar \
  --features M \
  --freq h \
  --seq_len 720 \
  --label_len 1 \
  --pred_len 96 \
  --enc_in 137 \
  --window_size 144 \
  --backbone mlp \
  --hidden_size 512 \
  --revin False \
  --init_mode last \
  --use_reparam True \
  --use_delta_scale True \
  --batch_size 256 \
  --learning_rate 0.001 \
  --lradj 1 \
  --train_epochs_stage1 30 \
  --train_epochs_stage2 10 \
  --patience 5 \
  --seed 2021 \
  --des 'Exp' \
  --itr 1

# pred_len 192: reference test MSE 0.1784 / MAE 0.2323
python -u run.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path solar_AL.txt \
  --model_id Solar \
  --model $model_name \
  --data Solar \
  --features M \
  --freq h \
  --seq_len 720 \
  --label_len 1 \
  --pred_len 192 \
  --enc_in 137 \
  --window_size 144 \
  --backbone mlp \
  --hidden_size 1024 \
  --revin False \
  --init_mode last \
  --use_reparam True \
  --use_delta_scale True \
  --batch_size 256 \
  --learning_rate 0.001 \
  --lradj 1 \
  --train_epochs_stage1 30 \
  --train_epochs_stage2 10 \
  --patience 5 \
  --seed 2021 \
  --des 'Exp' \
  --itr 1

# pred_len 336: reference test MSE 0.1867 / MAE 0.2476
python -u run.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path solar_AL.txt \
  --model_id Solar \
  --model $model_name \
  --data Solar \
  --features M \
  --freq h \
  --seq_len 720 \
  --label_len 1 \
  --pred_len 336 \
  --enc_in 137 \
  --window_size 144 \
  --backbone mlp \
  --hidden_size 1024 \
  --revin False \
  --init_mode zeros \
  --use_reparam False \
  --use_delta_scale False \
  --batch_size 256 \
  --learning_rate 0.002 \
  --lradj 3 \
  --train_epochs_stage1 30 \
  --train_epochs_stage2 10 \
  --patience 5 \
  --seed 2021 \
  --des 'Exp' \
  --itr 1

# pred_len 720: reference test MSE 0.1946 / MAE 0.2512
python -u run.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path solar_AL.txt \
  --model_id Solar \
  --model $model_name \
  --data Solar \
  --features M \
  --freq h \
  --seq_len 720 \
  --label_len 1 \
  --pred_len 720 \
  --enc_in 137 \
  --window_size 144 \
  --backbone mlp \
  --hidden_size 1024 \
  --revin False \
  --init_mode last \
  --use_reparam False \
  --use_delta_scale False \
  --batch_size 256 \
  --learning_rate 0.001 \
  --lradj 1 \
  --train_epochs_stage1 30 \
  --train_epochs_stage2 10 \
  --patience 5 \
  --seed 2021 \
  --des 'Exp' \
  --itr 1
