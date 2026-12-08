"""Slide figures for Q2a and Q2b, drawn only from the checked L4 sweeps.

Reads results/l4/sweep_q2a_l4.csv and sweep_q2b_l4.csv (every row has correct = 1,
N = 50,000 arrays per launch, int keys, median of 20 launches after warm-up, forward
and reverse passes) and writes figures/fig2_part2a_l4.png and figures/fig3_part2b_l4.png
at the 3440 x 1280 aspect ratio build_deck.py expects.

Effective throughput uses a logical byte count: 2 * N * d * 4 bytes (read d ints, write
d ints per array). It is not a DRAM counter.

Usage (from the repository root):
    python scripts/plot_part2_l4.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "results" / "l4"
OUT = ROOT / "figures"
BLUE, ORANGE, GREY = "#2F5D8A", "#D9822B", "#666666"
PEAK = 300.0  # L4 datasheet DRAM bandwidth, GB/s
FOOT = "NVIDIA L4, N = 50,000 arrays per launch, int. Median of 20 launches after a 3 s warm-up. Line: mean of the forward and reverse passes, band: the two passes. All rows verified."


def load(name):
    df = pd.read_csv(DATA / f"sweep_{name}_l4.csv", comment="#")
    assert (df["correct"] == 1).all(), f"{name}: unverified row"
    g = df.groupby("d")["median_ms"].agg(["mean", "min", "max"]).reset_index()
    g["N"] = int(df["N"].iloc[0])
    return g


def style(ax, ylabel):
    ax.set_xscale("log", base=2)
    ax.set_xlabel("d (array size)")
    ax.set_ylabel(ylabel)
    ax.grid(color="#DDDDDD")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def band(ax, g, y, color, label=None, marker="o"):
    ax.fill_between(g["d"], y["lo"], y["hi"], color=color, alpha=0.2, linewidth=0)
    ax.plot(g["d"], y["mean"], color=color, marker=marker, linewidth=2, label=label)


def figure(left, right, title, name):
    fig, axes = plt.subplots(1, 2, figsize=(10, 10 * 1280 / 3440 * 1.0 + 0.0), dpi=344)
    left(axes[0])
    right(axes[1])
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.text(0.01, 0.01, FOOT, fontsize=6, color=GREY)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(OUT / name)
    plt.close(fig)


a = load("q2a")
b = load("q2b")


def gbps(g, col):
    return 8.0 * g["N"] * g["d"] / (g[col] * 1e-3) / 1e9  # bytes / seconds


def q2a_left(ax):
    # throughput is highest where time is lowest, so min time gives the upper band edge
    y = {"mean": gbps(a, "mean"), "lo": gbps(a, "max"), "hi": gbps(a, "min")}
    band(ax, a, y, BLUE)
    ax.axhline(PEAK, color=GREY, linestyle="--", linewidth=1)
    ax.text(2.2, PEAK + 8, "L4 datasheet DRAM, 300 GB/s", fontsize=7, color=GREY)
    ax.set_ylim(0, 420)
    style(ax, "effective throughput (GB/s, logical bytes)")


def q2a_right(ax):
    ns = lambda col: a[col] * 1e6 / (a["N"] * a["d"])
    band(ax, a, {"mean": ns("mean"), "lo": ns("min"), "hi": ns("max")}, BLUE)
    ax.set_ylim(0, None)
    style(ax, "time per output element (ns)")


def q2b_left(ax):
    ns = lambda col: b[col] * 1e6 / (b["N"] * b["d"])
    band(ax, b, {"mean": ns("mean"), "lo": ns("min"), "hi": ns("max")}, ORANGE, marker="s")
    ax.set_ylim(0, None)
    style(ax, "time per element (ns)")
    ax.annotate("d = 512 → 513", xy=(513, ns("mean")[b["d"] == 513].iloc[0]), xytext=(40, 0.15),
                fontsize=7, color=GREY, arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))


def q2b_right(ax):
    eps = lambda col: b["N"] * b["d"] / (b[col] * 1e-3) / 1e9
    band(ax, b, {"mean": eps("mean"), "lo": eps("max"), "hi": eps("min")}, ORANGE, marker="s")
    ax.set_ylim(0, None)
    style(ax, "billions of elements sorted per second")


figure(q2a_left, q2a_right, "Q2a: 50,000 small merges in one launch", "fig2_part2a_l4.png")
figure(q2b_left, q2b_right, "Q2b: 50,000 small sorts in one launch, all passes in shared memory", "fig3_part2b_l4.png")
print("wrote fig2_part2a_l4.png and fig3_part2b_l4.png")
