"""Figure 3: benefit of fusing the router, from the JSONs of fig3_router_bench.py and fig3_layer_bench.py.

Usage:
    python wall_clock/plot_fig3.py                  # our B200 measurements in wall_clock/paper_results/
    python wall_clock/plot_fig3.py --router wall_clock/results/fig3_router.json \
        --router_large_r wall_clock/results/fig3_router_large_r.json \
        --layer wall_clock/results/fig3_layer.json --out wall_clock/results/fig3_fusion_benefit
    # writes <out>.pdf and <out>.png

Left    router alone, h=2048, M=4,096, r=16, over k: the unfused low-rank router
        (both matmuls in cuBLAS, then torch.topk on the (N, M) scores) against
        "Router + TopK (fused)", where the second matmul and the top-k share a kernel.
Middle  router alone, h=2048, M=4,096, k=4: the standard router with its matmul and
        top-k fused, against the low-rank router ("Router + TopK (fused)") at
        r = 16, 64, 512, 1024. The standard router does not depend on r, so its bar is
        the mean of its measurements over the rank sweep.
Right   whole layer, M=4,096, s=64, k=4, r=64, over h: the time that fusing the router
        saves, unfused minus fused, for MoE and for MoRE.

All panels use N = 262,144 tokens (B=256, T=1024) on one GPU. The figure is drawn at the
ICLR text width (5.5 in), so the point sizes below are the printed sizes.
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

PAPER = Path(__file__).resolve().parent / "paper_results"
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--router", default=str(PAPER / "fig3_router_b200.json"),
                help="fig3_router_bench.py output with the r sweep at r <= 128")
ap.add_argument("--router_large_r", default=str(PAPER / "fig3_router_large_r_b200.json"),
                help="fig3_router_bench.py output with the large ranks")
ap.add_argument("--layer", default=str(PAPER / "fig3_layer_b200.json"),
                help="fig3_layer_bench.py output")
ap.add_argument("--ks", type=int, nargs="+", default=[2, 4, 8])
ap.add_argument("--rs", type=int, nargs="+", default=[16, 64, 512, 1024])
ap.add_argument("--hs", type=int, nargs="+", default=[256, 1024, 2048, 4096])
ap.add_argument("--M-layer", type=int, default=4096)
ap.add_argument("--r-fixed", type=int, default=16)
ap.add_argument("--k-fixed", type=int, default=4)
ap.add_argument("--B", type=int, default=256)
ap.add_argument("--out", default="fig3_fusion_benefit")
ap.add_argument("--width", type=float, default=5.5)
ap.add_argument("--height", type=float, default=1.95)
a = ap.parse_args()

LR, TOPK, HATCH = "#1F77B4", "#E69F00", "///"
MOE, MORE = "#D62728", "#1F77B4"
FS_TICK, FS_LAB, FS_LEG, FS_VAL, FS_TITLE = 6.5, 7.5, 5.4, 5.4, 7.5

rows = {(row["B"], row["r"], row["k"]): row
        for row in json.loads(Path(a.router).read_text())["results"]}
large = {(row["B"], row["r"], row["k"]): row
         for row in json.loads(Path(a.router_large_r).read_text())["results"]}
layer = {(v["h"], v["M"]): v for v in json.loads(Path(a.layer).read_text()).values() if v}


def g(key, arm):
    v = rows[key][arm]
    return v["mean_us"] / 1e3, v["ci_us"] / 1e3


def lowrank_fused_topk_ms(r):
    """Low-rank "Router + TopK (fused)" at rank r, from whichever sweep measured it."""
    key = (a.B, r, a.k_fixed)
    src = rows if key in rows and "lr_unfused_topk_fused" in rows[key] else large
    return src[key]["lr_unfused_topk_fused"]["mean_us"] / 1e3


LABELS = {}       # ax -> [(text object, the bar top it sits on)]


def val(ax, x, y, ymax, fmt="{:.2f}"):
    t = ax.text(x, y + ymax * 0.015, fmt.format(y), ha="center", va="bottom",
                fontsize=FS_VAL, fontweight="bold")
    LABELS.setdefault(ax, []).append((t, y))
    return t


def fit_top(fig):
    """Shorten every y-axis to the least height that keeps the value labels clear
    of the legend. A label away from the legend only has to clear the axis top,
    so a panel whose tall bars sit away from the legend needs little headroom."""
    fig.canvas.draw()
    for ax, labelled in LABELS.items():
        inv = ax.transAxes.inverted()
        (lx0, ly0), (lx1, _) = inv.transform(ax.get_legend().get_window_extent())
        need = []
        for t, y in labelled:
            (x0, b), (x1, top) = inv.transform(t.get_window_extent())
            under = x1 > lx0 and x0 < lx1
            ceiling = (ly0 - 0.05) if under else (1.0 - 0.012)   # 0.05 for the legend border
            need.append(y / (ceiling - (top - b) - 0.015))
        ymax = max(need)
        ax.set_ylim(0, ymax)
        for t, y in labelled:
            t.set_y(y + ymax * 0.015)


def finish(ax, xs, labels, ymax, xlabel, title, ylabel=None, handles=None, ncol=1,
           loc="upper left"):
    ax.set_title(title, fontsize=FS_TITLE, pad=3)
    ax.set_xticks(xs, labels, fontsize=FS_TICK)
    ax.set_xlabel(xlabel, fontsize=FS_LAB, labelpad=1.5)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=FS_LAB, labelpad=1.5)
    ax.tick_params(axis="y", labelsize=FS_TICK, length=2, pad=1)
    ax.tick_params(axis="x", length=2, pad=1)
    ax.set_ylim(0, ymax)
    ax.grid(axis="y", alpha=0.3, linewidth=0.4, linestyle=":")
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(handles=handles, fontsize=FS_LEG, loc=loc, ncol=ncol, framealpha=0.95,
              handlelength=1.0, handletextpad=0.35, borderpad=0.25, labelspacing=0.2,
              columnspacing=0.8, borderaxespad=0.15)


fig, axes = plt.subplots(1, 3, figsize=(a.width, a.height))

# ---- Left: fusing the top-k, over k ----------------------------------------------
ax = axes[0]
W, OFF = 0.32, 0.22
xs = np.arange(len(a.ks))
tot, fus = [], []
for i, k in enumerate(a.ks):
    key = (a.B, a.r_fixed, k)
    mm, mm_ci = g(key, "lr_matmul_unfused")
    tk, tk_ci = g(key, "lr_topk")
    ax.bar(i - OFF, mm, W, color=LR, edgecolor="white", linewidth=0.4, zorder=2)
    ax.bar(i - OFF, tk, W, bottom=mm, color=TOPK, edgecolor="white", linewidth=0.4, zorder=2)
    f, f_ci = g(key, "lr_unfused_topk_fused")
    ax.bar(i + OFF, f, W, color=LR, edgecolor=TOPK, linewidth=0.0, hatch=HATCH, zorder=2)
    tot.append(mm + tk)
    fus.append(f)
ymax = max(tot + fus) * 1.30
for i, (t, f) in enumerate(zip(tot, fus)):
    val(ax, i - OFF, t, ymax)
    # nudged right so a short fused bar's label clears the tall unfused bar beside it
    ax.text(i + OFF + 0.05, f + ymax * 0.015, f"{f:.2f}", ha="center", va="bottom",
            fontsize=FS_VAL, fontweight="bold")
finish(ax, xs, [str(k) for k in a.ks], ymax, "Active experts $k$",
       "Fuse TopK for MoRE", ylabel="Time (ms)", ncol=2,
       handles=[Patch(facecolor=TOPK, edgecolor="white", label="TopK"),
                Patch(facecolor=LR, edgecolor=TOPK, hatch=HATCH, linewidth=0.0,
                      label="Router + TopK (fused)"),
                Patch(facecolor=LR, edgecolor="white", label="Router")])

# ---- Middle: standard router against the low-rank router over r ---------------
ax = axes[1]
moe_f = np.mean([rows[key]["dense_fused"]["mean_us"] for key in sorted(rows)
                 if key[0] == a.B and key[2] == a.k_fixed and "dense_fused" in rows[key]]) / 1e3
vals = [lowrank_fused_topk_ms(r) for r in a.rs]
ymax = max([moe_f] + vals) * 1.30
ax.bar(0, moe_f, 0.56, color=MOE, edgecolor="white", linewidth=0.4, zorder=2)
val(ax, 0, moe_f, ymax)
for i, (r, v) in enumerate(zip(a.rs, vals)):
    ax.bar(i + 1.3, v, 0.56, color=MORE, edgecolor="white", linewidth=0.4, zorder=2)
    val(ax, i + 1.3, v, ymax)
xs = [0] + [i + 1.3 for i in range(len(a.rs))]
ax.set_xlim(-0.55, xs[-1] + 0.55)
finish(ax, xs, [""] + [str(r) for r in a.rs], ymax, "Router rank $r$",
       "Low-rank router is faster", ncol=1, loc="upper right",
       handles=[Patch(facecolor=MOE, edgecolor="white", label="Standard router"),
                Patch(facecolor=MORE, edgecolor="white", label="Low-rank router")])

# ---- Right: time saved by fusing, over h -----------------------------------------
ax = axes[2]
W, OFF = 0.32, 0.22
xs = np.arange(len(a.hs))
sp_moe, sp_more = [], []
for h in a.hs:
    v = layer[(h, a.M_layer)]
    sp_moe.append(v["moe_unfused"]["fwd"] - v["moe_fused"]["fwd"])
    sp_more.append(v["more_unfused"]["fwd"] - v["more_fused"]["fwd"])
ymax = max(sp_moe + sp_more) * 1.30
for i, (sm, sr) in enumerate(zip(sp_moe, sp_more)):
    ax.bar(i - OFF, sm, W, color=MOE, edgecolor="white", linewidth=0.4, zorder=2)
    ax.bar(i + OFF, sr, W, color=MORE, edgecolor="white", linewidth=0.4, zorder=2)
    val(ax, i - OFF - 0.04, sm, ymax, "{:.1f}")
    val(ax, i + OFF + 0.04, sr, ymax, "{:.1f}")
finish(ax, xs, [str(h) for h in a.hs], ymax, "Hidden dim $h$",
       "Fusing saves more for MoRE", ylabel="Time saved by fusing (ms)", ncol=2,
       handles=[Patch(facecolor=MOE, edgecolor="white", label="MoE"),
                Patch(facecolor=MORE, edgecolor="white", label="MoRE ($r{=}64$)")])

fit_top(fig)
fig.tight_layout(pad=0.35, w_pad=1.1)
fit_top(fig)
for ext in ("pdf", "png"):
    fig.savefig(f"{a.out}.{ext}", dpi=200, bbox_inches="tight")
print("middle: standard router %.2f ms | low-rank router %s" % (moe_f, ", ".join(
    f"r={r}: {v:.2f}" for r, v in zip(a.rs, vals))))
print("right:  MoE saves %s" % ", ".join(f"h={h}: {s:.2f} ms" for h, s in zip(a.hs, sp_moe)))
print("        MoRE saves %s" % ", ".join(f"h={h}: {s:.2f} ms" for h, s in zip(a.hs, sp_more)))
print(f"wrote {a.out}.pdf")
