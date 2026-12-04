#!/bin/bash
# AdaRDiff: Electricity, linear backbone, lookback 720.
#
# Each block uses the configuration that gave the lowest validation MSE for
# this (dataset, horizon) pair in our hyper-parameter search.
# Run from the repository root:
#     bash scripts/AdaRDiff_linear_720/Electricity.sh
#
# Metrics are appended to results/AdaRDiff_linear_Electricity.csv and
# checkpoints are kept under checkpoints/<setting>/.

model_name=AdaRDiff

# pred_len 96: reference test MSE 0.1310 / MAE 0.2254
python -u run.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path Electricity.csv \
  --model_id Electricity \
  --model $model_name \
  --data custom \
  --features M \
  --freq h \
  --seq_len 720 \
  --label_len 1 \
  --pred_len 96 \
  --enc_in 321 \
  --window_size 168 \
  --backbone linear \
  --revin True \
  --init_mode mean \
  --use_reparam True \
  --use_delta_scale True \
  --batch_size 256 \
  --learning_rate 0.002 \
  --lradj 3 \
  --train_epochs_stage1 30 \
  --train_epochs_stage2 10 \
  --patience 5 \
  --seed 2021 \
  --des 'Exp' \
  --itr 1

# pred_len 192: reference test MSE 0.1459 / MAE 0.2414
python -u run.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path Electricity.csv \
  --model_id Electricity \
  --model $model_name \
  --data custom \
  --features M \
  --freq h \
  --seq_len 720 \
  --label_len 1 \
  --pred_len 192 \
  --enc_in 321 \
  --window_size 168 \
  --backbone linear \
  --revin False \
  --init_mode zeros \
  --use_reparam True \
  --use_delta_scale True \
  --batch_size 256 \
  --learning_rate 0.002 \
  --lradj 3 \
  --train_epochs_stage1 30 \
  --train_epochs_stage2 10 \
  --patience 5 \
  --seed 2021 \
  --des 'Exp' \
  --itr 1

# pred_len 336: reference test MSE 0.1611 / MAE 0.2588
python -u run.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path Electricity.csv \
  --model_id Electricity \
  --model $model_name \
  --data custom \
  --features M \
  --freq h \
  --seq_len 720 \
  --label_len 1 \
  --pred_len 336 \
  --enc_in 321 \
  --window_size 168 \
  --backbone linear \
  --revin False \
  --init_mode zeros \
  --use_reparam True \
  --use_delta_scale True \
  --batch_size 256 \
  --learning_rate 0.002 \
  --lradj 3 \
  --train_epochs_stage1 30 \
  --train_epochs_stage2 10 \
  --patience 5 \
  --seed 2021 \
  --des 'Exp' \
  --itr 1

# pred_len 720: reference test MSE 0.1957 / MAE 0.2954
python -u run.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path Electricity.csv \
  --model_id Electricity \
  --model $model_name \
  --data custom \
  --features M \
  --freq h \
  --seq_len 720 \
  --label_len 1 \
  --pred_len 720 \
  --enc_in 321 \
  --window_size 168 \
  --backbone linear \
  --revin False \
  --init_mode last \
  --use_reparam True \
  --use_delta_scale True \
  --batch_size 256 \
  --learning_rate 0.002 \
  --lradj 3 \
  --train_epochs_stage1 30 \
  --train_epochs_stage2 10 \
  --patience 5 \
  --seed 2021 \
  --des 'Exp' \
  --itr 1
