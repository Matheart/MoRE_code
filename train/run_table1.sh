#!/bin/bash
# Train one model of Table 1 (40B tokens of the mixture, 4 GPUs).
#
# Usage:
#   DATA=/data/mixture_len1024_tok64000000000_uint16.npy \
#   OUT=runs bash train/run_table1.sh <setup> <arm>
#
#   setup  s32h1024 | s64h512 | s128h512 | s64h512_large
#   arm    moe | more
#
# Models (k = 4, L = 12, r = 64 for MoRE; active FLOPs matched within each setup):
#   s32h1024       MoE-128  (s=32)  vs MoRE-1536 (s'=24)   h=1024, 16 heads, 4 KV heads
#   s64h512        MoE-256  (s=64)  vs MoRE-1792 (s'=56)   h=512,  8 heads, 2 KV heads
#   s128h512       MoE-256  (s=128) vs MoRE-1792 (s'=112)  h=512,  8 heads, 2 KV heads
#   s64h512_large  MoE-1024 (s=64)  vs MoRE-8192 (s'=52)   h=512,  expert parallel
#
# The first three setups use train/train_fineweb_mix.py (data parallel, Hugging Face
# Trainer). The large pair uses train/train_fineweb_mix_ep.py, because MoRE-8192 does
# not fit on one GPU with fp32 master weights. All runs: global learning rate 1e-3 for
# every parameter including the router, Switch loss with coefficient 0.001, 152,584
# steps of 256 x 1,024 tokens. flash_cute needs flash-attn-4 on B200 GPUs; use
# ATTN=sdpa elsewhere. Evaluation: eval/run_table1_eval.sh on the saved checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
SETUP=${1:?setup: s32h1024 | s64h512 | s128h512 | s64h512_large}
ARM=${2:?arm: moe | more}
DATA=${DATA:?set DATA to the mixture .npy file}
OUT=${OUT:-runs}
ATTN=${ATTN:-flash_cute}
STEPS=152584
EVERY=19073      # 152,584 = 8 x 19,073: the last evaluation falls on the last step

case "$SETUP" in
  s32h1024)      H=1024; HEADS=16; KV=4; MOE_M=128;  MOE_S=32;  MORE_M=1536; MORE_S=24  ;;
  s64h512)       H=512;  HEADS=8;  KV=2; MOE_M=256;  MOE_S=64;  MORE_M=1792; MORE_S=56  ;;
  s128h512)      H=512;  HEADS=8;  KV=2; MOE_M=256;  MOE_S=128; MORE_M=1792; MORE_S=112 ;;
  s64h512_large) H=512;  HEADS=8;  KV=2; MOE_M=1024; MOE_S=64;  MORE_M=8192; MORE_S=52  ;;
  *) echo "unknown setup $SETUP"; exit 2 ;;
esac
if [ "$ARM" = "more" ]; then
  ARCH="--num_local_experts $MORE_M --intermediate_size $MORE_S --low_rank --router_rank 64"
  NAME=${SETUP}_more${MORE_M}
else
  ARCH="--num_local_experts $MOE_M --intermediate_size $MOE_S"
  NAME=${SETUP}_moe${MOE_M}
fi

if [ "$SETUP" = "s64h512_large" ]; then
  # Expert parallel over 4 GPUs with local routing. Long runs can be split into jobs with
  # --stop_after_hours; each job resumes from the newest state in --output_dir.
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  torchrun --standalone --nproc_per_node=4 train/train_fineweb_mix_ep.py \
    --data_path "$DATA" --num_train_tokens 60000000000 --num_val_tokens 5120000 \
    --hidden_size $H --num_heads $HEADS --num_key_value_heads $KV --num_layers 12 \
    --num_experts_per_tok 4 $ARCH \
    --batch_size 256 --max_length 1024 --max_steps $STEPS --warmup_ratio 0.05 \
    --lr 1e-3 --router_aux_loss_coef 0.001 --lb_shards 4 \
    --attn_implementation "$ATTN" --torch_compile 1 \
    --log_every 200 --eval_every $EVERY --save_every 10000 --keep_resume 1 \
    --final_save_dtype fp32 --resume auto \
    --output_dir "$OUT/$NAME"
else
  torchrun --standalone --nproc_per_node=4 train/train_fineweb_mix.py \
    --data_path "$DATA" --num_train_tokens 60000000000 --num_val_tokens 5120000 \
    --hidden_size $H --num_heads $HEADS --num_key_value_heads $KV --num_layers 12 \
    --num_experts_per_tok 4 $ARCH \
    --batch_size 64 --gradient_accumulation_steps 1 --max_length 1024 \
    --max_steps $STEPS --lr_scheduler cosine --warmup_ratio 0.05 \
    --weight_decay 0.01 --max_grad_norm 1.0 \
    --lr 1e-3 --router_lr_r1 1e-3 --router_lr_r2 1e-3 --router_aux_loss_coef 0.001 \
    --attn_implementation "$ATTN" --torch_compile --num_workers 2 \
    --log_steps 200 --eval_steps $EVERY \
    --save_strategy steps --save_steps $EVERY --save_total_limit 1 \
    --output_dir "$OUT/$NAME"
fi
