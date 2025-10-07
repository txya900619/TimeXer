export CUDA_VISIBLE_DEVICES=0

model_name=TimeXer

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --train_epochs 30\
  --batch_size 16\
  --model_id LOT_no_patch \
  --model $model_name \
  --k_fold_iter 10\
  --data LOT \
  --seq_len 16 \
  --label_len 4 \
  --pred_len 16 \
  --inputs_merge fix\
  --patch_len 1 \
  --features M \
  --e_layers 1 \
  --enc_in 3 \
  --patience 5 \
  --des 'Exp' \
  --d_model 256\
  --d_ff 256 \
  --num_workers 8 \
  --dropout 0.1 \
  --gpu 0 \
  --itr 1 2>&1 | tee ./checkpoints/exp5.txt