#!/bin/bash
# Evaluate one Table 1 checkpoint on 4 GPUs: the six downstream tasks and Val PPL.
#
# Usage:
#   DATA=/data/mixture_len1024_tok64000000000_uint16.npy \
#   bash eval/run_table1_eval.sh <checkpoint_dir> <moe|more> [out_dir]
#
#   checkpoint_dir  runs/<name>/checkpoint-152584 (train_fineweb_mix.py)
#                   or runs/<name>/hf_final     (train_fineweb_mix_ep.py)
#   out_dir         default <checkpoint_dir>/eval
#
# All tasks are 0-shot on the full evaluation sets. The generative tasks take the longest,
# so the tasks are split over the GPUs: TriviaQA alone, NQ-Open with WinoGrande,
# HellaSwag alone, and ARC-Easy with SciQ followed by the validation perplexity.
# eval/summarize_table1.py then prints the row of Table 1.
set -uo pipefail
cd "$(dirname "$0")/.."
CK=${1:?checkpoint directory}
ARM=${2:?moe or more}
OUT=${3:-$CK/eval}
DATA=${DATA:?set DATA to the mixture .npy file}
case "$ARM" in
  moe)  FLAGS="" ;;
  more) FLAGS="--low_rank --r 64" ;;
  *) echo "arm must be moe or more"; exit 2 ;;
esac
mkdir -p "$OUT"

SHARDS=("triviaqa_f1" "nq_open_f1,winogrande" "hellaswag" "arc_easy,sciq")
for i in 0 1 2 3; do
  (
    CUDA_VISIBLE_DEVICES=$i python eval/eval_checkpoint.py --ckpt "$CK" $FLAGS \
        --tasks "${SHARDS[$i]}" --limit 0 --num_fewshot 0 --batch_size auto \
        --output_json "$OUT/shard$i.json" > "$OUT/shard$i.log" 2>&1
    echo "shard $i (${SHARDS[$i]}) exit code $?"
    if [ "$i" -eq 3 ]; then
      CUDA_VISIBLE_DEVICES=$i python eval/val_ppl.py --ckpt "$CK" $FLAGS --data_path "$DATA" \
          --output_json "$OUT/val_ppl.json" > "$OUT/val_ppl.log" 2>&1
      echo "val_ppl exit code $?"
    fi
  ) &
done
wait
python eval/summarize_table1.py "$OUT"
