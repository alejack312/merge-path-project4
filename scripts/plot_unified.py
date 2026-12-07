"""Plot the unified sweeps of one GPU for the slides.

Reads the CSVs written by `check_and_time --sweep` in results/unified/ and writes
PNG figures to results/figures/. Each CSV holds a forward pass (small d first)
followed by a reverse pass. For every (question, d) we draw the mean of the two
passes as the line, and both passes as a shaded band, so the run-to-run spread
stays visible.

Usage (from the repository root):
    python scripts/plot_unified.py                    # T4 data in results/unified/
    python scripts/plot_unified.py --gpu l4           # L4 data in results/l4/ (scripts/run_l4.sh)

Each GPU reads sweep_q1_<gpu>.csv, sweep_q2a_<gpu>.csv, sweep_q2b_<gpu>.csv and
sweep_q3_thrust_<gpu>.csv, and writes its figures to results/figures/<gpu>/
(the T4 keeps results/figures/ itself, where its slide figures already live).
"""

import argparse

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
# Per GPU: data folder, figure folder, label and datasheet memory bandwidth in GB/s.
GPUS = {
    "t4": (ROOT / "results" / "unified", ROOT / "results" / "figures", "Tesla T4", 320.0),
    "l4": (ROOT / "results" / "l4", ROOT / "results" / "figures" / "l4", "NVIDIA L4", 300.0),
}
DATA, OUT, GPU_NAME, PEAK_GBS, TAG = None, None, None, None, None


def method() -> str:
    return (f"{GPU_NAME}. Median of 20 launches after a 3 s warm-up. "
            "Line: mean of forward and reverse passes, band: the two passes.")

# Two series per figure at most. Blue and orange stay distinct for common colour-vision
# deficiencies, and every series also gets its own marker shape and a text label.
BLUE, ORANGE, GREY = "#1f6fb4", "#d9822b", "#6b6b6b"


def load(name: str) -> pd.DataFrame:
    """Reads one sweep CSV, skipping the # provenance lines, and checks every row is correct."""
    df = pd.read_csv(DATA / name, comment="#")
    bad = df[df["correct"] != 1]
    if not bad.empty:
        raise SystemExit(f"{name}: {len(bad)} rows are not marked correct, refusing to plot them")
    return df


def summarize(df: pd.DataFrame, question: str) -> pd.DataFrame:
    """One row per d: mean, min and max over the forward and reverse passes."""
    rows = df[df["question"] == question]
    g = rows.groupby("d")
    out = pd.DataFrame({
        "ms_mean": g["median_ms"].mean(), "ms_min": g["median_ms"].min(), "ms_max": g["median_ms"].max(),
        "ns_mean": g["ns_per_elem"].mean(), "ns_min": g["ns_per_elem"].min(), "ns_max": g["ns_per_elem"].max(),
        "passes": g.size(),
    }).reset_index()
    return out.sort_values("d")


def finish(fig, ax, title: str, filename: str) -> None:
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold")
    ax.grid(True, which="major", color="#dddddd", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, method(), fontsize=7.5, color=GREY)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / filename, dpi=200)
    plt.close(fig)
    print(f"wrote {OUT / filename}")


def series(ax, s: pd.DataFrame, y: str, color: str, marker: str, label: str) -> None:
    ax.fill_between(s["d"], s[f"{y}_min"], s[f"{y}_max"], color=color, alpha=0.18, linewidth=0)
    ax.plot(s["d"], s[f"{y}_mean"], color=color, marker=marker, markersize=4.5, linewidth=1.8, label=label)


def plot_q1() -> None:
    s = summarize(load(f"sweep_q1_{TAG}.csv"), "q1")
    for c in ("ms_mean", "ms_min", "ms_max"):
        s[c.replace("ms", "us")] = s[c] * 1000.0
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.fill_between(s["d"], s["us_min"], s["us_max"], color=BLUE, alpha=0.18, linewidth=0)
    ax.plot(s["d"], s["us_mean"], color=BLUE, marker="o", markersize=4.5, linewidth=1.8)
    ax.set_xscale("log", base=2)
    ax.set_ylim(0, max(8.0, s["us_max"].max() * 1.2))
    ax.set_xlabel("d = |A| + |B| (one block, d threads)")
    ax.set_ylabel("kernel time (µs)")
    finish(fig, ax, "Q1: one merge in one block stays at launch cost", "q1_time_vs_d.png")


def plot_q2() -> None:
    a = summarize(load(f"sweep_q2a_{TAG}.csv"), "q2a")
    b = summarize(load(f"sweep_q2b_{TAG}.csv"), "q2b")
    n = int(load(f"sweep_q2a_{TAG}.csv")["N"].iloc[0])
    fig, ax = plt.subplots(figsize=(7, 4))
    series(ax, a, "ns", BLUE, "o", "Q2a: batch merge")
    series(ax, b, "ns", ORANGE, "s", "Q2b: batch sort")
    ax.set_xscale("log", base=2)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(f"d (array size), N = {n:,} arrays per launch")
    ax.set_ylabel("time per output element (ns)")
    # d = 513 is the one block size with a 17th warp holding a single thread, so it jumps.
    j = a[a["d"] == 513]
    if not j.empty:
        ax.annotate("d = 513", (513, float(j["ns_mean"].iloc[0])), xytext=(150, 0.13),
                    fontsize=8, color=GREY, arrowprops={"arrowstyle": "-", "color": GREY, "lw": 0.8})
    ax.legend(frameon=False)
    finish(fig, ax, "Q2: many small merges and sorts in one launch", "q2_ns_per_elem_vs_d.png")


def plot_q3() -> None:
    df = load(f"sweep_q3_thrust_{TAG}.csv")
    k = summarize(df, "q3")
    t = summarize(df, "q3_thrust")

    fig, ax = plt.subplots(figsize=(7, 4))
    series(ax, k, "ms", BLUE, "o", "Merge Path, partition + merge (ours)")
    series(ax, t, "ms", ORANGE, "s", "thrust::merge")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("d = |A| + |B|")
    ax.set_ylabel("kernel time (ms)")
    ax.legend(frameon=False)
    finish(fig, ax, "Q3: one large merge against Thrust", "q3_time_vs_d.png")

    # Effective bandwidth: every element is read once and written once, 4 bytes each.
    # The slower pass (ms_max) gives the lower bandwidth.
    for s in (k, t):
        s["gbs_mean"] = 8.0 * s["d"] / (s["ms_mean"] * 1e6)
        s["gbs_min"] = 8.0 * s["d"] / (s["ms_max"] * 1e6)
        s["gbs_max"] = 8.0 * s["d"] / (s["ms_min"] * 1e6)
    fig, ax = plt.subplots(figsize=(7, 4))
    series(ax, k, "gbs", BLUE, "o", "Merge Path, partition + merge (ours)")
    series(ax, t, "gbs", ORANGE, "s", "thrust::merge")
    ax.axhline(PEAK_GBS, color=GREY, linestyle="--", linewidth=1)
    ax.text(k["d"].min(), PEAK_GBS * 0.96, f"{GPU_NAME} datasheet peak, {PEAK_GBS:.0f} GB/s", color=GREY, fontsize=8, va="top")
    ax.set_xscale("log", base=2)
    ax.set_ylim(0, PEAK_GBS * 1.08)
    ax.set_xlabel("d = |A| + |B|")
    ax.set_ylabel("effective bandwidth (GB/s, 8 bytes per element)")
    ax.legend(frameon=False, loc="lower right")
    finish(fig, ax, "Q3: effective bandwidth against the datasheet peak", "q3_bandwidth_vs_d.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpu", choices=sorted(GPUS), default="t4")
    TAG = ap.parse_args().gpu
    DATA, OUT, GPU_NAME, PEAK_GBS = GPUS[TAG]
    plot_q1()
    plot_q2()
    plot_q3()
