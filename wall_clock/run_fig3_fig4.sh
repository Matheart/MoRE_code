#!/bin/bash
# Measure and plot Figures 3 and 4 on one GPU (the paper used one NVIDIA B200).
#
# Usage:
#   bash wall_clock/run_fig3_fig4.sh [out_dir]        # default wall_clock/results
#
# On a B200, Figure 3 takes about 5 minutes and Figure 4 about 15 minutes. Our
# measurements are in wall_clock/paper_results/, and the plot scripts read those files
# when they are run without arguments.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-wall_clock/results}
mkdir -p "$OUT"

# Figure 3: router alone at h=2048, M=4096, T=1024, 200 calls after 50 warm-ups
# (left and middle), and the whole layer at M=4096 over h (right).
python wall_clock/fig3_router_bench.py --h 2048 --M 4096 --T 1024 --warmup 50 --iters 200 \
    --B-list 256 --r-list 16,32,64,128 --k-list 2,4,8 --output "$OUT/fig3_router.json"
python wall_clock/fig3_router_bench.py --h 2048 --M 4096 --T 1024 --warmup 50 --iters 200 \
    --B-list 256 --r-list 512,1024 --k-list 4 --arms lr_unfused_topk_fused \
    --output "$OUT/fig3_router_large_r.json"
python wall_clock/fig3_layer_bench.py --hs 256,1024,2048,4096 --ms 4096 --warmup 10 --trials 30 \
    --out "$OUT/fig3_layer.json"
python wall_clock/plot_fig3.py --router "$OUT/fig3_router.json" \
    --router_large_r "$OUT/fig3_router_large_r.json" --layer "$OUT/fig3_layer.json" \
    --out "$OUT/fig3_fusion_benefit"

# Figure 4: one layer at inference over the (h, M) grid, s=64, k=4, r=64, N=262,144.
python wall_clock/fig4_prefill_heatmap.py --warmup 50 --trials 200 --out "$OUT/fig4_prefill.json"
python wall_clock/plot_fig4.py --json "$OUT/fig4_prefill.json" --out "$OUT/fig4_prefill_heatmap"
