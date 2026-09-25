#!/bin/bash
# Train one phonebook configuration of Figure 5 on one GPU.
#
# Usage:
#   bash train/run_phonebook.sh <moe|more> <h> <s> <num_records> [datasets_dir] [out_dir]
#   bash train/run_phonebook.sh more 256 8 300000
#
# The dataset datasets/phonebook_<num_records>_seed42 must exist (data/generate_phonebook.py).
# Figure 5 uses two sweeps at k=4, L=6, with r=16 for MoRE:
#   vary h at s=8:   h in 64, 128, 256, 512;  MoE M = 32;  MoRE M' = h(s-2)/4 = 96..768
#   vary s at h=64:  s in 8, 16, 32, 64;      MoE M = 4s;  MoRE M' = 96, 224, 480, 992
# The learning rate of each configuration is the one our calibration picked (the best
# char_acc on a short run). The capacity of a configuration is the largest num_records
# for which the run stops with str_acc > 0.9 within 1,500 epochs.
set -euo pipefail
cd "$(dirname "$0")/.."
ARM=${1:?moe or more}; H=${2:?h}; S=${3:?s}; N=${4:?num_records}
DATA_DIR=${5:-datasets}; OUT=${6:-runs}

case "${ARM}_h${H}s${S}" in
  moe_h64s8)    M=32;  LR=1e-3 ;;   more_h64s8)   M=96;  LR=1e-3 ;;
  moe_h128s8)   M=32;  LR=1e-3 ;;   more_h128s8)  M=192; LR=5e-4 ;;
  moe_h256s8)   M=32;  LR=5e-4 ;;   more_h256s8)  M=384; LR=3e-4 ;;
  moe_h512s8)   M=32;  LR=3e-4 ;;   more_h512s8)  M=768; LR=7e-5 ;;
  moe_h64s16)   M=64;  LR=5e-4 ;;   more_h64s16)  M=224; LR=5e-4 ;;
  moe_h64s32)   M=128; LR=5e-4 ;;   more_h64s32)  M=480; LR=3e-4 ;;
  moe_h64s64)   M=256; LR=1e-4 ;;   more_h64s64)  M=992; LR=1e-4 ;;
  *) echo "not a Figure 5 configuration: ${ARM} h=${H} s=${S}"; exit 2 ;;
esac
EXTRA=""
[ "$ARM" = "more" ] && EXTRA="--low_rank --r 16"

# Checkpoints every 5,000 steps, so that long runs (large phonebooks) can be resumed with
# --resume_from_checkpoint <out>/checkpoint-<step>.
python train/train_phonebook.py \
  --phone_path "$DATA_DIR/phonebook_${N}_seed42" \
  --hidden_size "$H" --intermediate_size "$S" --num_local_experts "$M" $EXTRA \
  --num_experts_per_tok 4 --num_layers 6 --num_heads 4 --num_key_value_heads 4 \
  --batch_size 1024 --num_epochs 1500 --lr "$LR" --lr_scheduler constant_with_warmup \
  --warmup_ratio 0.05 --weight_decay 0.01 --adam_beta2 0.95 --max_grad_norm 1.0 \
  --router_aux_loss_coef 0.001 --eval_steps 200 --log_steps 50 --num_workers 2 \
  --save_strategy steps --save_steps 5000 \
  --output_dir "$OUT/phonebook_${ARM}_h${H}s${S}_${N}"
