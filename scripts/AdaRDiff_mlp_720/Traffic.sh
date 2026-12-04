#!/bin/bash
# AdaRDiff: Traffic, mlp backbone, lookback 720.
#
# Each block uses the configuration that gave the lowest validation MSE for
# this (dataset, horizon) pair in our hyper-parameter search.
# Run from the repository root:
#     bash scripts/AdaRDiff_mlp_720/Traffic.sh
#
# Metrics are appended to results/AdaRDiff_mlp_Traffic.csv and
# checkpoints are kept under checkpoints/<setting>/.

model_name=AdaRDiff

# pred_len 96: reference test MSE 0.3669 / MAE 0.2651
python -u run.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path traffic.csv \
  --model_id Traffic \
  --model $model_name \
  --data custom \
  --features M \
  --freq h \
  --seq_len 720 \
  --label_len 1 \
  --pred_len 96 \
  --enc_in 862 \
  --window_size 168 \
  --backbone mlp \
  --hidden_size 1024 \
  --revin True \
  --init_mode zeros \
  --use_reparam True \
  --use_delta_scale True \
  --batch_size 256 \
  --learning_rate 0.01 \
  --lradj 3 \
  --train_epochs_stage1 30 \
  --train_epochs_stage2 10 \
  --patience 5 \
  --seed 2021 \
  --des 'Exp' \
  --itr 1

# pred_len 192: reference test MSE 0.3820 / MAE 0.2719
python -u run.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path traffic.csv \
  --model_id Traffic \
  --model $model_name \
  --data custom \
  --features M \
  --freq h \
  --seq_len 720 \
  --label_len 1 \
  --pred_len 192 \
  --enc_in 862 \
  --window_size 168 \
  --backbone mlp \
  --hidden_size 1024 \
  --revin True \
  --init_mode zeros \
  --use_reparam True \
  --use_delta_scale True \
  --batch_size 256 \
  --learning_rate 0.01 \
  --lradj 3 \
  --train_epochs_stage1 30 \
  --train_epochs_stage2 10 \
  --patience 5 \
  --seed 2021 \
  --des 'Exp' \
  --itr 1

# pred_len 336: reference test MSE 0.3963 / MAE 0.2789
python -u run.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path traffic.csv \
  --model_id Traffic \
  --model $model_name \
  --data custom \
  --features M \
  --freq h \
  --seq_len 720 \
  --label_len 1 \
  --pred_len 336 \
  --enc_in 862 \
  --window_size 168 \
  --backbone mlp \
  --hidden_size 1024 \
  --revin True \
  --init_mode zeros \
  --use_reparam True \
  --use_delta_scale True \
  --batch_size 256 \
  --learning_rate 0.01 \
  --lradj 3 \
  --train_epochs_stage1 30 \
  --train_epochs_stage2 10 \
  --patience 5 \
  --seed 2021 \
  --des 'Exp' \
  --itr 1

# pred_len 720: reference test MSE 0.4341 / MAE 0.2981
python -u run.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path traffic.csv \
  --model_id Traffic \
  --model $model_name \
  --data custom \
  --features M \
  --freq h \
  --seq_len 720 \
  --label_len 1 \
  --pred_len 720 \
  --enc_in 862 \
  --window_size 168 \
  --backbone mlp \
  --hidden_size 1024 \
  --revin True \
  --init_mode last \
  --use_reparam True \
  --use_delta_scale True \
  --batch_size 256 \
  --learning_rate 0.005 \
  --lradj 1 \
  --train_epochs_stage1 30 \
  --train_epochs_stage2 10 \
  --patience 5 \
  --seed 2021 \
  --des 'Exp' \
  --itr 1
