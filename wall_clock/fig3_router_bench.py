"""Figure 3, left and middle: wall-clock of the router alone at inference (one GPU).

Usage (the two runs behind the paper figure; wall_clock/run_fig3_fig4.sh runs all of Figure 3):
    python wall_clock/fig3_router_bench.py --B-list 256 --r-list 16,32,64,128 --k-list 2,4,8 \
        --output wall_clock/results/fig3_router.json
    python wall_clock/fig3_router_bench.py --B-list 256 --r-list 512,1024 --k-list 4 \
        --arms lr_unfused_topk_fused --output wall_clock/results/fig3_router_large_r.json

For every (B, r, k), with N = B * T tokens, h = 2048 and M = 4,096 experts in bf16, the
script times the router at inference, where no load-balancing statistic is needed:

    dense_fused            standard router: x Wd^T and the top-k in one kernel,
                           router_kernel/inference/fused_matmul_topk.py, Wd of shape (M, h)
    lr_matmul_unfused      low-rank router, z = x W1^T and l = z W2^T in cuBLAS ("Router")
    lr_topk                torch.topk on the (N, M) scores l ("TopK")
    lr_unfused_topk_fused  z = x W1^T in cuBLAS, then z W2^T and the top-k in one kernel,
                           fused_matmul_topk.py ("Router + TopK (fused)")
    lr_fused               optional: both matmuls and the top-k in one kernel,
                           router_kernel/inference/fused_low_rank_topk.py

W1 = R_2 has shape (r, h) and W2 = R_1 has shape (M, r). The left panel compares the
unfused stack (lr_matmul_unfused + lr_topk) with lr_unfused_topk_fused over k at r=16.
The middle panel compares dense_fused, which does not depend on r, with
lr_unfused_topk_fused at r = 16, 64, 512 and 1024 and k=4. The large ranks come from the
second run, which times only that arm.

Every arm is called --warmup times and then --iters times, with a CUDA event pair around
each call. The JSON holds the mean and the 95% confidence half-width in microseconds.
Before the first measurement of each new (N, r), the GPU runs 200 large matmuls to reach
a steady clock, and the selected kernels are compiled. Our B200 measurements are in
wall_clock/paper_results/fig3_router_b200.json and fig3_router_large_r_b200.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scattermoe")]

import numpy as np
import torch

from router_kernel.inference.fused_low_rank_topk import fused_low_rank_topk
from router_kernel.inference.fused_matmul_topk import fused_matmul_topk

ARMS = ("dense_fused", "lr_matmul_unfused", "lr_topk", "lr_unfused_topk_fused", "lr_fused")
DEFAULT_ARMS = "dense_fused,lr_matmul_unfused,lr_topk,lr_unfused_topk_fused"


def benchmark_with_ci(fn, warmup: int, iters: int) -> np.ndarray:
    """Per-call times in microseconds, one CUDA event pair per call."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    return np.array([starts[i].elapsed_time(ends[i]) * 1000 for i in range(iters)])


def ci_stats(times_us: np.ndarray) -> tuple[float, float]:
    """Mean and 95% confidence half-width."""
    return float(np.mean(times_us)), float(1.96 * np.std(times_us, ddof=1) / np.sqrt(len(times_us)))


def steady_clock() -> None:
    """Run large matmuls until the GPU clock is steady."""
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    for _ in range(200):
        _ = x @ x.t()
    torch.cuda.synchronize()
    del x
    torch.cuda.empty_cache()


def make_arms(N: int, h: int, M: int, k: int, r: int, arms: list[str]):
    """Inputs and one closure per arm. The random draws follow a fixed order: x, Wd, W1, W2."""
    torch.manual_seed(42)
    dt = torch.bfloat16
    x = torch.randn(N, h, device="cuda", dtype=dt)
    Wd = torch.randn(M, h, device="cuda", dtype=dt) * 0.02     # standard router, (M, h)
    W1 = torch.randn(r, h, device="cuda", dtype=dt) * 0.02     # R_2, (r, h)
    W2 = torch.randn(M, r, device="cuda", dtype=dt) * 0.02     # R_1, (M, r)
    # Input of the lr_topk arm, the (N, M) scores, allocated only when that arm runs.
    logits = (x @ W1.t()) @ W2.t() if "lr_topk" in arms else None

    def lr_matmul_unfused():
        z = x @ W1.t()
        return z @ W2.t()

    def lr_unfused_topk_fused():
        z = x @ W1.t()
        return fused_matmul_topk(z, W2, k)

    return {
        "dense_fused": lambda: fused_matmul_topk(x, Wd, k),
        "lr_matmul_unfused": lr_matmul_unfused,
        "lr_topk": lambda: torch.topk(logits, k, dim=-1),
        "lr_unfused_topk_fused": lr_unfused_topk_fused,
        "lr_fused": lambda: fused_low_rank_topk(x, W1, W2, k),
    }


def int_list(s: str) -> list[int]:
    return [int(v) for v in s.split(",") if v.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h", type=int, default=2048)
    ap.add_argument("--M", type=int, default=4096)
    ap.add_argument("--T", type=int, default=1024, help="sequence length; N = B * T")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--B-list", type=int_list, required=True)
    ap.add_argument("--r-list", type=int_list, required=True)
    ap.add_argument("--k-list", type=int_list, required=True)
    ap.add_argument("--arms", default=DEFAULT_ARMS, help=f"comma-separated subset of {', '.join(ARMS)}")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    arms = [s for s in a.arms.split(",") if s]
    assert set(arms) <= set(ARMS), f"unknown arm in {arms}"

    combos = [(B, r, k) for B in a.B_list for r in a.r_list for k in a.k_list]
    device_name = torch.cuda.get_device_name()
    print(f"device: {device_name}; {len(combos)} (B, r, k) combinations; arms {arms}", flush=True)
    results, seen = [], set()
    for B, r, k in combos:
        N = B * a.T
        fns = make_arms(N, a.h, a.M, k, r, arms)
        if (N, r) not in seen:
            steady_clock()
            for name in arms:
                try:
                    for _ in range(3):
                        fns[name]()
                except Exception as exc:  # noqa: BLE001, a kernel that cannot compile at this r
                    print(f"  {name} does not run at r={r}: {type(exc).__name__}", flush=True)
            torch.cuda.synchronize()
            seen.add((N, r))
        t0 = time.time()
        row = {"B": B, "r": r, "k": k, "N": N}
        for name in arms:
            try:
                mean, ci = ci_stats(benchmark_with_ci(fns[name], a.warmup, a.iters))
            except Exception as exc:  # noqa: BLE001
                print(f"  {name} failed at B={B} r={r} k={k}: {type(exc).__name__}: {exc}", flush=True)
                mean, ci = float("nan"), float("nan")
            row[name] = {"mean_us": mean, "ci_us": ci}
            print(f"  B={B:4d} r={r:5d} k={k:2d}  {name:22s} {mean:10.1f} +/- {ci:.1f} us", flush=True)
        print(f"  ({time.time() - t0:.1f} s)", flush=True)
        results.append(row)
        del fns
        torch.cuda.empty_cache()

    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({
        "device_name": device_name,
        "args": {"h": a.h, "M": a.M, "T": a.T, "warmup": a.warmup, "iters": a.iters},
        "results": results}, indent=2))
    print(f"wrote {a.output}")


if __name__ == "__main__":
    main()
