"""Figure 4: plot the prefill heatmaps from the JSON of fig4_prefill_heatmap.py.

Usage:
    python wall_clock/plot_fig4.py --json wall_clock/paper_results/fig4_prefill_b200.json \
        --out fig4_prefill_heatmap
    # writes fig4_prefill_heatmap.pdf and .png; with the paper JSON this is paper Figure 4

Three panels over the (h, M) grid: (a) forward time of the MoE layer, (b) forward time of
the MoRE layer, on one shared log color scale in milliseconds, and (c) the speedup
T_MoE / T_MoRE on a diverging scale centred at 1. Every cell is labelled with its value.
"""
import argparse
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--json", required=True)
ap.add_argument("--out", default="fig4_prefill_heatmap")
ap.add_argument("--t1", default="MoE Layer")
ap.add_argument("--t2", default=r"MoRE Layer ($r{=}64$)")
ap.add_argument("--t3", default=r"Speedup $T_{\mathrm{MoE}}/T_{\mathrm{MoRE}}$")
a = ap.parse_args()

FS_LAB, FS_TICK, FS_CELL, FS_TITLE = 13, 10, 7.5, 19
FIGSIZE = (13.5, 4.25)

live = [v for v in json.load(open(a.json)).values() if v]
HS = sorted({v["h"] for v in live})
MS = sorted({v["M"] for v in live})


def mlab(m):
    return f"{m // 1024}K" if m >= 1024 else str(m)


def grid(key):
    g = np.full((len(HS), len(MS)), np.nan)
    for v in live:
        if v.get(key) is not None:
            g[HS.index(v["h"]), MS.index(v["M"])] = v[key]
    return g


def panel(ax, g, cmap, norm, fmt, title, fs):
    cm = plt.get_cmap(cmap)
    im = ax.imshow(g, origin="lower", cmap=cm, norm=norm, aspect=len(MS) / len(HS))
    ax.set_xticks(range(len(MS)), [mlab(m) for m in MS], fontsize=FS_TICK)
    ax.set_yticks(range(len(HS)), [str(h) for h in HS], fontsize=FS_TICK)
    ax.set_xlabel(r"Num experts ($M$)", fontsize=FS_LAB)
    ax.set_ylabel(r"Hidden dim ($h$)", fontsize=FS_LAB)
    ax.set_title(title, fontsize=FS_TITLE)
    for i in range(len(HS)):
        for j in range(len(MS)):
            v = g[i, j]
            if np.isnan(v):
                continue
            r, gg, b, _ = cm(norm(v))
            lum = 0.2126 * r + 0.7152 * gg + 0.0722 * b
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=fs,
                    color="white" if lum < 0.5 else "black")
    return im


A, B = grid("fwd_moe"), grid("fwd_more")
SP = A / B
fig, axes = plt.subplots(1, 3, figsize=FIGSIZE)
tn = LogNorm(vmin=np.nanmin([A, B]), vmax=np.nanmax([A, B]))
im0 = panel(axes[0], A, "viridis", tn, "{:.1f}", a.t1, FS_CELL)
im1 = panel(axes[1], B, "viridis", tn, "{:.1f}", a.t2, FS_CELL)
lo, hi = np.nanmin(SP), np.nanmax(SP)
sn = TwoSlopeNorm(vmin=min(0.95, lo), vcenter=1.0, vmax=max(1.05, hi))
im2 = panel(axes[2], SP, "RdBu_r", sn, "{:.2f}\u00d7", a.t3, FS_CELL - 1.0)
for ax, im, lab in zip(axes, (im0, im1, im2), ("Time (ms)", "Time (ms)", "speedup")):
    cax = make_axes_locatable(ax).append_axes("right", size="4.5%", pad=0.10, axes_class=plt.Axes)
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=FS_TICK - 2)
    cb.set_label(lab, fontsize=FS_LAB - 3)
fig.tight_layout(rect=[0, 0, 1, 1.0])
for ext in ("pdf", "png"):
    fig.savefig(f"{a.out}.{ext}", dpi=160, bbox_inches="tight")
print(f"{a.out}.pdf  speedup {lo:.2f}-{hi:.2f}x  MoE {np.nanmin(A):.1f}-{np.nanmax(A):.1f} ms  "
      f"MoRE {np.nanmin(B):.1f}-{np.nanmax(B):.1f} ms")
