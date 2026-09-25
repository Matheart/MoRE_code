"""Figure 4: forward wall-clock of one MoE layer against one MoRE layer at inference (prefilling).

Usage (one GPU; the paper used an NVIDIA B200):
    python wall_clock/fig4_prefill_heatmap.py --warmup 50 --trials 200 \
        --out wall_clock/results/fig4_prefill.json
    python wall_clock/plot_fig4.py --json wall_clock/results/fig4_prefill.json \
        --out wall_clock/results/fig4_prefill_heatmap

Grid: h in {64, ..., 4096} and M in {64, ..., 8192}, both arms with the same M, s=64,
k=4, r=64, N = 262,144 tokens (B=256, T=1024), bf16. The two layers have identical
ScatterMoE SwiGLU experts and differ only in the router:

    MoE layer   standard router: logits = x Wd^T in cuBLAS, torch.topk, softmax over the k
    MoRE layer  both low-rank matmuls and the top-k in one kernel
                (router_kernel/inference/fused_low_rank_topk.py), softmax over the k

At inference no balancing statistic is needed, so neither arm forms a softmax over all M
experts. Each cell reports the mean forward time over --trials calls after --warmup
calls, timed with one CUDA event pair around the loop, after a few large matmuls that
hold the GPU clock steady. Our B200 measurements are in
wall_clock/paper_results/fig4_prefill_b200.json.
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
from scattermoe.mlp import GLUMLP

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--N", type=int, default=262144, help="tokens, B=256 x T=1024")
ap.add_argument("--s", type=int, default=64, help="expert width")
ap.add_argument("--k", type=int, default=4)
ap.add_argument("--r", type=int, default=64)
ap.add_argument("--warmup", type=int, default=50)
ap.add_argument("--trials", type=int, default=200)
ap.add_argument("--hs", default="64,128,256,512,1024,2048,4096")
ap.add_argument("--ms", default="64,128,256,512,1024,2048,4096,8192")
ap.add_argument("--out", default="fig4_prefill.json")
a = ap.parse_args()

DEV, DT = "cuda", torch.bfloat16
N, S, K, R = a.N, a.s, a.k, a.r
HS = [int(v) for v in a.hs.split(",")]
MS = [int(v) for v in a.ms.split(",")]

_stab = torch.randn(4096, 4096, device=DEV, dtype=DT)


def stabilize():
    """Hold the clock steady between cells."""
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


def moe_router(x, Wd):
    """Standard router at inference: dense matmul, top-k, softmax over the k."""
    logits = x @ Wd.T
    topv, topi = torch.topk(logits, K, dim=-1)
    return torch.softmax(topv.float(), dim=-1).to(x.dtype), topi.to(torch.int32)


def more_router(x, W1, W2):
    """MoRE at inference: both matmuls and the top-k in one kernel, one sweep over M."""
    topv, topi = fused_low_rank_topk(x, W1, W2, K)
    return torch.softmax(topv.float(), dim=-1).to(x.dtype), topi


def run_cell(h, M):
    # Autograd stays on, as in the paper's measurement: the expert weights require grad.
    torch.manual_seed(0)
    x = torch.randn(N, h, device=DEV, dtype=DT)
    Wd = torch.randn(M, h, device=DEV, dtype=DT) * 0.02
    W1 = torch.randn(R, h, device=DEV, dtype=DT) * 0.02
    W2 = torch.randn(M, R, device=DEV, dtype=DT) * 0.02
    mlp = GLUMLP(h, S, M, K).to(DEV).to(DT)

    def fwd_moe():
        w, i = moe_router(x, Wd)
        return mlp(x, w, i)

    def fwd_more():
        w, i = more_router(x, W1, W2)
        return mlp(x, w, i)

    stabilize()
    t_moe = timeit(fwd_moe)
    stabilize()
    t_more = timeit(fwd_more)
    return dict(h=h, M=M, fwd_moe=t_moe, fwd_more=t_more)


res = {}
print(f"N={N} s={S} k={K} r={R} bf16 warmup={a.warmup} trials={a.trials}", flush=True)
for h in HS:
    for M in MS:
        key = f"{h}_{M}"
        try:
            res[key] = v = run_cell(h, M)
            print(f"h={h:5} M={M:5}  MoE {v['fwd_moe']:8.2f} ms  MoRE {v['fwd_more']:7.2f} ms  "
                  f"speedup {v['fwd_moe'] / v['fwd_more']:5.2f}x", flush=True)
        except torch.cuda.OutOfMemoryError:
            res[key] = None
            print(f"h={h:5} M={M:5}  out of memory", flush=True)
        except Exception as e:
            res[key] = None
            print(f"h={h:5} M={M:5}  failed: {type(e).__name__}: {e}", flush=True)
        finally:
            torch.cuda.empty_cache()
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
print("wrote", a.out)
