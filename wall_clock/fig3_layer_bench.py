"""Figure 3, right: time that fusing the router saves in one whole MoE or MoRE layer (one GPU).

Usage (the run behind the paper figure; wall_clock/run_fig3_fig4.sh runs all of Figure 3):
    python wall_clock/fig3_layer_bench.py --hs 256,1024,2048,4096 --ms 4096 \
        --warmup 10 --trials 30 --out wall_clock/results/fig3_layer.json

One layer is the router followed by ScatterMoE's SwiGLU experts, forward pass only, with
s=64, k=4, r=64 and N = 262,144 tokens (B=256, T=1024) in bf16. Four arms differ only in
the router, and every arm combines the k expert outputs with the softmax over the k
selected scores:

    moe_unfused   standard router: logits = x Wd^T in cuBLAS, then torch.topk
    moe_fused     x Wd^T and the top-k in one kernel, router_kernel/inference/fused_matmul_topk.py
    more_unfused  low-rank router: (x W1^T) W2^T in cuBLAS, then torch.topk
    more_fused    both low-rank matmuls and the top-k in one kernel,
                  router_kernel/inference/fused_low_rank_topk.py

The figure plots, at M=4,096 and each h, the time that fusing saves:
moe_unfused - moe_fused and more_unfused - more_fused.

Timing of each arm in each (h, M) cell: a few large matmuls hold the GPU clock steady,
one call is made untimed, then the mean over --trials calls after --warmup calls is taken
with one CUDA event pair around the loop. The first cell is run once untimed before the
grid, so start-up costs do not fall on it. The inputs and weights require gradients, so
autograd records the graph as it would in a model. No backward is run. Our B200
measurements, with 10 warm-ups and 30 trials, are in wall_clock/paper_results/fig3_layer_b200.json.
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scattermoe")]

import torch

from router_kernel.inference.fused_low_rank_topk import fused_low_rank_topk
from router_kernel.inference.fused_matmul_topk import fused_matmul_topk
from scattermoe.mlp import GLUMLP

ARMS = ("moe_unfused", "moe_fused", "more_unfused", "more_fused")

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--N", type=int, default=262144, help="tokens, B=256 x T=1024")
ap.add_argument("--s", type=int, default=64, help="expert width")
ap.add_argument("--k", type=int, default=4)
ap.add_argument("--r", type=int, default=64)
ap.add_argument("--hs", default="256,1024,2048,4096")
ap.add_argument("--ms", default="4096")
ap.add_argument("--warmup", type=int, default=10)
ap.add_argument("--trials", type=int, default=30)
ap.add_argument("--out", default="fig3_layer.json")
a = ap.parse_args()

DEV, DT = "cuda", torch.bfloat16
N, S, K, R = a.N, a.s, a.k, a.r
_stab = torch.randn(4096, 4096, device=DEV, dtype=DT)


def stabilize():
    """Hold the clock steady before each arm."""
    for _ in range(3):
        _ = _stab @ _stab
    torch.cuda.synchronize()


def timeit(fn):
    for _ in range(a.warmup):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(a.trials):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / a.trials


def run_cell(h, M):
    torch.manual_seed(0)
    x = torch.randn(N, h, device=DEV, dtype=DT).requires_grad_(True)
    Wd = (torch.randn(M, h, device=DEV, dtype=DT) * 0.02).requires_grad_(True)
    W1 = (torch.randn(R, h, device=DEV, dtype=DT) * 0.02).requires_grad_(True)
    W2 = (torch.randn(M, R, device=DEV, dtype=DT) * 0.02).requires_grad_(True)
    mlp = GLUMLP(h, S, M, K).to(DEV).to(DT)

    def route(arm):
        if arm == "moe_unfused":
            tv, ti = torch.topk(x @ Wd.T, K, dim=-1)
            return tv, ti.to(torch.int32)
        if arm == "moe_fused":
            return fused_matmul_topk(x, Wd, K)
        if arm == "more_unfused":
            tv, ti = torch.topk((x @ W1.T) @ W2.T, K, dim=-1)
            return tv, ti.to(torch.int32)
        return fused_low_rank_topk(x, W1, W2, K)

    def fwd(arm):
        for p in (x, Wd, W1, W2, *mlp.parameters()):
            p.grad = None
        tv, ti = route(arm)
        weights = torch.softmax(tv.float(), -1).to(DT)
        return mlp(x, weights, ti).float().sum()

    row = {"h": h, "M": M}
    for arm in ARMS:
        stabilize()
        fwd(arm)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        row[arm] = {"fwd": timeit(lambda: fwd(arm)),
                    "peak_GB": torch.cuda.max_memory_allocated() / 2**30}
    return row


cells = [(h, M) for h in map(int, a.hs.split(",")) for M in map(int, a.ms.split(","))]
print(f"N={N} s={S} k={K} r={R} bf16 warmup={a.warmup} trials={a.trials}", flush=True)
res = {}
for i, (h, M) in enumerate([cells[0]] + cells):
    try:
        row = run_cell(h, M)
    except torch.cuda.OutOfMemoryError:
        row = {"h": h, "M": M, **{arm: {"skipped": "OOM"} for arm in ARMS}}
    torch.cuda.empty_cache()
    if i == 0:
        continue                        # start-up pass of the first cell, not recorded
    res[f"{h}_{M}"] = row
    print(f"h={h:5} M={M:5}  fwd ms  " + "  ".join(
        f"{arm} {row[arm]['fwd']:7.2f}" if "fwd" in row[arm] else f"{arm} skip" for arm in ARMS),
        flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
print("wrote", a.out)
