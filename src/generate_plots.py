import os
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "legend.fontsize": 9.5,
    "figure.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

os.makedirs("figures", exist_ok=True)

C_BLUE   = "#1f5a99"
C_ORANGE = "#d95f02"
C_GREEN  = "#1b9e77"
C_RED    = "#c0392b"
C_PURPLE = "#7570b3"
C_GRAY   = "#555555"

# ---------------------------------------------------------------------------
# Figure 1 (Slide 1): Part 1 — Merge Path Geometry & Rectangular Clamping
# ---------------------------------------------------------------------------
def make_fig1():
    A = [1, 2, 5, 6, 6, 9, 11, 15, 16]
    B = [4, 7, 8, 10, 12, 13, 14]
    m, n = len(A), len(B)

    fig, ax = plt.subplots(figsize=(7.2, 5.8), dpi=300)
    ax.grid(False)

    for i in range(m):
        for j in range(n):
            val = 1 if A[i] < B[j] else 0
            color = "#e8f1fa" if val == 1 else "#fdecea"
            rect = patches.Rectangle((j, i), 1, 1, facecolor=color, edgecolor="#cccccc", lw=0.8)
            ax.add_patch(rect)
            ax.text(j + 0.5, i + 0.5, str(val), ha="center", va="center",
                    color="#2c5282" if val == 1 else "#9b2c2c", fontsize=10, fontweight="bold")

    px, py = [0], [0]
    i, j = 0, 0
    while i < m or j < n:
        if i < m and (j == n or A[i] <= B[j]):
            i += 1
        else:
            j += 1
        px.append(j)
        py.append(i)
    ax.plot(px, py, color=C_BLUE, lw=3.2, label="Merge Path (0/1 frontier)", zorder=5)
    ax.scatter(px, py, color=C_BLUE, s=26, zorder=6)

    diag = 10
    low_a  = max(0, diag - n)
    high_a = min(diag, m)
    ax.plot([diag - high_a, diag - low_a], [high_a, low_a],
            color=C_ORANGE, lw=2.2, ls="--", label=f"Clamped diagonal $\\Delta_{{{diag}}}$", zorder=4)
    ax.scatter([diag - high_a, diag - low_a], [high_a, low_a], color=C_ORANGE, s=60, zorder=7)
    ax.text(diag - high_a + 0.18, high_a - 0.16, f"K=({diag-high_a},{high_a})",
            color=C_ORANGE, fontsize=9.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.88))
    ax.text(diag - low_a - 1.38, low_a - 0.18, f"P=({diag-low_a},{low_a})",
            color=C_ORANGE, fontsize=9.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.88))

    inter_a, inter_b = 6, 4
    ax.scatter([inter_b], [inter_a], color=C_RED, s=95, zorder=8,
               label=f"Intersection ({inter_b},{inter_a}) → M[{diag}]")

    ax.set_xlim(0, n)
    ax.set_ylim(m, 0)
    ax.set_xticks(np.arange(n) + 0.5)
    ax.set_xticklabels([f"B[{j}]={B[j]}" for j in range(n)], fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(m) + 0.5)
    ax.set_yticklabels([f"A[{i}]={A[i]}" for i in range(m)], fontsize=9)
    ax.set_title("Part 1: Merge Path & Clamped Diagonal Search", pad=22)

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=2, frameon=True, facecolor="white")
    plt.tight_layout()
    plt.savefig("figures/fig1_part1_merge_path.png", dpi=300, bbox_inches="tight")
    plt.close()

# ---------------------------------------------------------------------------
# Figure 2 (Slide 2): Part 2a — Batched Merge Bandwidth & L2 Cache Regime
# ---------------------------------------------------------------------------
def make_fig2():
    df = pd.read_csv("part2_results.csv")
    f16_int = df[(df["mode"] == "fixed_total_16M") & (df["type"] == "int")]
    f16_flt = df[(df["mode"] == "fixed_total_16M") & (df["type"] == "float")]
    fn50    = df[(df["mode"] == "fixed_N_50k")     & (df["type"] == "int")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=300)

    x = np.arange(len(f16_int))
    w = 0.36
    ax1.bar(x - w/2, f16_int["merge_gbs"], width=w, color=C_BLUE, label="int (32-bit)")
    ax1.bar(x + w/2, f16_flt["merge_gbs"], width=w, color=C_GREEN, label="float (32-bit)")
    ax1.axhline(300, color=C_RED, ls=":", lw=1.6, label="L4 Peak DRAM (300 GB/s)")
    d1024_gbs = f16_int.iloc[-1]["merge_gbs"]
    ax1.annotate("66.7% occ.\n(1 blk/SM)", xy=(9, d1024_gbs + 2), xytext=(6.4, 266),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.3),
                 fontsize=9, fontweight="bold", color=C_RED)
    ax1.set_xticks(x)
    ax1.set_xticklabels(f16_int["d"].astype(str), rotation=30)
    ax1.set_xlabel("Merged pair size d = |A| + |B|")
    ax1.set_ylabel("Effective Bandwidth (GB/s)")
    ax1.set_ylim(0, 328)
    ax1.set_title("Part 2a: Bandwidth vs. d (Fixed 16.7M Elements)")
    ax1.legend(loc="lower left")

    peak_l2 = fn50["merge_gbs"].max()
    ax2.plot(fn50["d"], fn50["gpu_merge_ms"], "o-", color=C_BLUE, lw=2.2, label="GPU Time (ms)")
    ax2_r = ax2.twinx()
    ax2_r.plot(fn50["d"], fn50["merge_gbs"], "s--", color=C_ORANGE, lw=2.0, label="Eff. Bandwidth (GB/s)")
    ax2_r.grid(False)
    ax2_r.axvspan(16, 128, color="#fef3c7", alpha=0.5)
    ax2_r.annotate(f"Fits in 48 MB\nL2 Cache\n(up to {peak_l2:.0f} GB/s)",
                   xy=(100, fn50.loc[fn50["d"] == 100, "merge_gbs"].values[0]),
                   xytext=(285, 470),
                   arrowprops=dict(arrowstyle="->", color="#92400e", lw=1.4),
                   fontsize=9, fontweight="bold", color="#92400e",
                   bbox=dict(boxstyle="round,pad=0.25", facecolor="#fffbeb", edgecolor="#f59e0b", lw=0.8))
    ax2.set_xlabel("Merged pair size d (N = 50,000 pairs)")
    ax2.set_ylabel("GPU Kernel Time (ms)", color=C_BLUE)
    ax2_r.set_ylabel("Effective Bandwidth (GB/s)", color=C_ORANGE)
    ax2_r.set_ylim(180, 585)
    ax2.set_title("Part 2a: Scaling & L2 Cache Regime (N = 50k)")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="center right")

    plt.tight_layout()
    plt.savefig("figures/fig2_part2a_batch_merge.png", dpi=300, bbox_inches="tight")
    plt.close()

# ---------------------------------------------------------------------------
# Figure 3 (Slide 3): Part 2b — On-Chip Sort & Integrated Stream Pipeline
# ---------------------------------------------------------------------------
def make_fig3():
    df2  = pd.read_csv("part2_results.csv")
    pipe = pd.read_csv("part2_pipeline_results.csv")

    f16_int = df2[(df2["mode"] == "fixed_total_16M") & (df2["type"] == "int")]
    f16_flt = df2[(df2["mode"] == "fixed_total_16M") & (df2["type"] == "float")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), dpi=300)

    ax1.plot(f16_int["d"], f16_int["gpu_sort_ms"], "o-", color=C_BLUE, lw=2.2, label="int (32-bit)")
    ax1.plot(f16_flt["d"], f16_flt["gpu_sort_ms"], "s--", color=C_ORANGE, lw=2.0, label="float (32-bit)")
    y500 = f16_flt.loc[f16_flt["d"] == 500, "gpu_sort_ms"].values[0]
    ax1.annotate("Non-pow2 warp tail\n(d = 100, 500)", xy=(500, y500), xytext=(150, 2.22),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.3),
                 fontsize=9, fontweight="bold", color=C_RED)

    peak_spd = max(f16_int["sort_speedup"].max(), f16_flt["sort_speedup"].max())
    peak_thr = max(f16_int["sort_melems_s"].max(), f16_flt["sort_melems_s"].max()) / 1000.0
    ax1.text(0.97, 0.25,
             f"Peak vs. CPU std::sort:\n• {peak_spd:.0f}× speedup (DRAM)\n• {peak_thr:.1f}B elems/s (d=16)",
             transform=ax1.transAxes, ha="right", va="bottom", fontsize=9,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfdf5", edgecolor=C_GREEN, lw=1.0))
    ax1.set_xlabel("Array size d (Fixed 16.7M total elements)")
    ax1.set_ylabel("GPU Kernel Time (ms)")
    ax1.set_ylim(0.5, 2.68)
    ax1.set_title("Part 2b: On-Chip Batched Sort Time vs. d")
    ax1.legend(loc="lower right")

    labels_a = [
        "Unified\n(Page Faults)",
        "Pageable\n+ Sync",
        "Unified\n+ Prefetch",
        "Pinned\n+ Sync",
        "Pinned +\n8 Streams",
        "Mapped\n(1-Pass Sort)",
    ]
    order_a = ["unified_pagefault", "pageable_sync", "unified_prefetch",
               "pinned_sync", "pinned_8streams_bf", "mapped_zerocopy"]
    colors_a = [C_RED, C_GRAY, C_PURPLE, C_BLUE, C_GREEN, C_ORANGE]
    vals_a = [pipe.loc[pipe["mode"] == m, "time_ms"].values[0] for m in order_a]

    y = np.arange(len(labels_a))
    ax2.barh(y, vals_a, color=colors_a, height=0.62)
    for yi, v in enumerate(vals_a):
        spd = vals_a[1] / v
        ax2.text(v + 1.5, yi, f"{v:.1f} ms ({spd:.2f}×)", va="center", fontsize=9, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels_a, fontsize=9.5)
    ax2.set_xlim(0, max(vals_a) * 1.42)
    ax2.set_xlabel("End-to-End Time (ms, lower is better)")
    ax2.set_title("Part 2b: End-to-End Pipeline (256 MB PCIe)")
    ax2.invert_yaxis()

    plt.tight_layout()
    plt.savefig("figures/fig3_part2b_sort_and_pipeline.png", dpi=300, bbox_inches="tight")
    plt.close()

# ---------------------------------------------------------------------------
# Figure 4 (Slide 4): Part 3 — Block Tuning & Stage Breakdown
# ---------------------------------------------------------------------------
def make_fig4():
    tune = pd.read_csv("part3_block_tuning.csv")
    scal = pd.read_csv("part3_scaling.csv")
    flt  = scal[(scal["type"] == "float") & (scal["d"] >= 10_000_000)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5), dpi=300)

    x = np.arange(len(tune))
    bars = ax1.bar(x, tune["k5_total_ms"], color=C_BLUE, width=0.62, label="Total (Stage 1 + Stage 2)")
    best_idx = int(tune["k5_total_ms"].idxmin())
    bars[best_idx].set_color(C_GREEN)
    ax1.plot(x, tune["k5_part_ms"] * 10, "o--", color=C_ORANGE, lw=1.8, label="Stage 1 Partition × 10")
    ax1.annotate(f"Optimal: P={int(tune.loc[best_idx,'blocks'])}\n(4×58 SMs, {tune.loc[best_idx,'k5_total_ms']:.3f} ms)",
                 xy=(best_idx, tune.loc[best_idx, "k5_total_ms"]),
                 xytext=(0.3, 0.85),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.5),
                 fontsize=9, fontweight="bold", color=C_GREEN)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{m}×\n({b})" for m, b in zip(tune["mult_sm"], tune["blocks"])], fontsize=8)
    ax1.set_xlabel("Grid Size P (Multiple of 58 SMs)")
    ax1.set_ylabel("Execution Time (ms)")
    ax1.set_ylim(0, 1.00)
    ax1.set_title("Part 3 Tuning: Scaling Blocks P (n = 20M floats)")
    ax1.legend(loc="upper right", fontsize=9)

    xs = np.arange(len(flt))
    pct100 = 100.0 * flt.iloc[-1]["part_ms"] / flt.iloc[-1]["twostage_ms"]
    ax2.bar(xs, flt["merge_ms"], color=C_BLUE, width=0.55, label="Stage 2: Sliding-Window Merge")
    ax2.bar(xs, flt["part_ms"], bottom=flt["merge_ms"], color=C_ORANGE, width=0.55,
            label=f"Stage 1: Global Partitioning ({pct100:.1f}% at 100M)")
    for idx_i, (_, row) in enumerate(flt.iterrows()):
        pct = 100.0 * row["part_ms"] / row["twostage_ms"]
        ax2.text(idx_i, row["twostage_ms"] + 0.08, f"Part:\n{pct:.1f}%",
                 ha="center", fontsize=8.5, color=C_ORANGE, fontweight="bold")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"{int(v//1_000_000)}M" for v in flt["d"]])
    ax2.set_xlabel("Total Merged Size d = |A| + |B| (floats)")
    ax2.set_ylabel("GPU Kernel Time (ms)")
    ax2.set_ylim(0, 4.15)
    ax2.set_title("Part 3: Stage 1 Partitioning vs. Stage 2 Merge")
    ax2.legend(loc="upper left")

    plt.tight_layout()
    plt.savefig("figures/fig4_part3_tuning_stages.png", dpi=300, bbox_inches="tight")
    plt.close()

# ---------------------------------------------------------------------------
# Figure 5 (Slide 5): Part 3 — Scaling & CUDA Thrust Comparison
# ---------------------------------------------------------------------------
def make_fig5():
    scal = pd.read_csv("part3_scaling.csv")
    flt  = scal[scal["type"] == "float"]
    flt_big = flt[flt["d"] >= 10_000_000]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=300)

    d_M = flt_big["d"] / 1e6
    ax1.plot(d_M, flt_big["naive_ms"],    "^-",  color=C_RED,    lw=2.2, label="Naive Multi-Block GPU")
    ax1.plot(d_M, flt_big["thrust_ms"],   "s--", color=C_PURPLE, lw=2.2, label="CUDA Thrust (CUB)")
    ax1.plot(d_M, flt_big["twostage_ms"], "o-",  color=C_GREEN,  lw=2.6, label="Ours: Two-Stage Merge Path")

    last = flt_big.iloc[-1]
    vs_naive  = last["naive_ms"] / last["twostage_ms"]
    vs_thrust = last["thrust_ms"] / last["twostage_ms"]

    ax1.annotate(f"{vs_naive:.2f}× faster\nthan Naive", xy=(100, last["naive_ms"]), xytext=(58, 7.2),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.3),
                 fontsize=9.5, fontweight="bold", color=C_RED)
    # The ratio is not printed here: it comes from a harness that does not check Thrust's output,
    # and the slide quotes the checked unified sweep (1.10x at 100M) beside this figure.
    ax1.annotate("Thrust output unchecked\nin this harness.\nChecked ratio: slide text", xy=(100, last["twostage_ms"]), xytext=(52, 0.85),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.5),
                 fontsize=9.5, fontweight="bold", color=C_GREEN,
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#ecfdf5", edgecolor=C_GREEN, lw=0.8))
    ax1.set_xlabel("Total Merged Size d (Millions of floats)")
    ax1.set_ylabel("GPU Execution Time (ms)")
    ax1.set_ylim(0, max(flt_big["naive_ms"]) * 1.1)
    ax1.set_title("Part 3: Large Merge Scaling (10M–100M floats)")
    ax1.legend(loc="upper left")

    x = np.arange(len(flt_big))
    w = 0.26
    spd_naive  = flt_big["cpu_ms"] / flt_big["naive_ms"]
    spd_thrust = flt_big["cpu_ms"] / flt_big["thrust_ms"]
    spd_ours   = flt_big["cpu_ms"] / flt_big["twostage_ms"]
    peak_flt   = spd_ours.max()

    ax2.bar(x - w, spd_naive,  width=w, color=C_RED,    label="Naive GPU")
    ax2.bar(x,     spd_thrust, width=w, color=C_PURPLE, label="CUDA Thrust")
    ax2.bar(x + w, spd_ours,   width=w, color=C_GREEN,  label="Ours: Two-Stage MP")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{int(v//1_000_000)}M" for v in flt_big["d"]])
    ax2.set_xlabel("Total Merged Size d (floats)")
    ax2.set_ylabel("Speedup over CPU std::merge (×)")
    ax2.set_ylim(0, peak_flt * 1.25)
    ax2.set_title(f"Part 3: Speedup over Serial CPU (Peak {peak_flt:.0f}×)")
    ax2.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig("figures/fig5_part3_scaling_thrust.png", dpi=300, bbox_inches="tight")
    plt.close()

# ---------------------------------------------------------------------------
# Figure 6 (Slide 6): Part 3 Memory Placement & Project-Wide Speedup Summary
# ---------------------------------------------------------------------------
def make_fig6():
    mem = pd.read_csv("part3_memory_placement.csv")
    df2 = pd.read_csv("part2_results.csv")
    df3 = pd.read_csv("part3_scaling.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), dpi=300)

    labels_b = [
        "Two-Stage\n(VRAM)",
        "Naive\n(VRAM)",
        "Two-Stage\n(Pinned E2E)",
        "Two-Stage\n(Mapped)",
        "Two-Stage\n(Pageable E2E)",
        "Naive\n(Mapped!)",
    ]
    order_b = ["twostage_vram_kernel", "naive_vram_kernel",
               "twostage_pinned_e2e", "twostage_mapped",
               "twostage_pageable_e2e", "naive_mapped"]
    colors_b = [C_GREEN, C_BLUE, C_PURPLE, C_ORANGE, C_GRAY, C_RED]
    vals_b = [mem.loc[mem["mode"] == m, "time_ms"].values[0] for m in order_b]

    xb = np.arange(len(labels_b))
    ax1.bar(xb, vals_b, color=colors_b, width=0.58)
    ax1.set_yscale("log")
    for xi, v in enumerate(vals_b):
        ax1.text(xi, v * 1.25, f"{v:.2f} ms", ha="center", fontsize=8.3, fontweight="bold")

    slowdown = vals_b[5] / vals_b[0]
    pin_spd  = vals_b[4] / vals_b[2]
    ax1.annotate(f"{slowdown:.0f}× slower\nthan VRAM!", xy=(5, vals_b[5]), xytext=(2.6, 125),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.5),
                 fontsize=9.2, fontweight="bold", color=C_RED)
    ax1.text(0.03, 0.94, f"Pinned E2E is {pin_spd:.2f}× faster\nthan Pageable E2E",
             transform=ax1.transAxes, ha="left", va="top", fontsize=8.8, fontweight="bold", color=C_PURPLE,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#f5f3ff", edgecolor=C_PURPLE, lw=0.8))
    ax1.set_xticks(xb)
    ax1.set_xticklabels(labels_b, fontsize=8.3)
    ax1.set_ylabel("Execution Time (ms, log scale)")
    ax1.set_ylim(0.3, 520)
    ax1.set_title("Part 3: Memory Placement (Large Merge, 20M)")

    # Panel B: Project-Wide Peak Speedup Summary (Parts 2a, 2b, 3 — DRAM Regime)
    p2a_int = df2[(df2["mode"] == "fixed_total_16M") & (df2["type"] == "int")]["merge_speedup"].max()
    p2a_flt = df2[(df2["mode"] == "fixed_total_16M") & (df2["type"] == "float")]["merge_speedup"].max()
    p2b_int = df2[(df2["mode"] == "fixed_total_16M") & (df2["type"] == "int")]["sort_speedup"].max()
    p2b_flt = df2[(df2["mode"] == "fixed_total_16M") & (df2["type"] == "float")]["sort_speedup"].max()
    p3_int  = df3[(df3["type"] == "int")   & (df3["d"] >= 10_000_000)]["speedup_cpu"].max()
    p3_flt  = df3[(df3["type"] == "float") & (df3["d"] >= 10_000_000)]["speedup_cpu"].max()

    cats = ["Part 2a\nBatch Merge\n(16.7M)", "Part 2b\nBatch Sort\n(16.7M)", "Part 3\nLarge Merge\n(10M–100M)"]
    int_spds = [p2a_int, p2b_int, p3_int]
    flt_spds = [p2a_flt, p2b_flt, p3_flt]

    xs = np.arange(len(cats))
    w = 0.34
    b1 = ax2.bar(xs - w/2, int_spds, width=w, color=C_BLUE,  label="int (32-bit)")
    b2 = ax2.bar(xs + w/2, flt_spds, width=w, color=C_GREEN, label="float (32-bit)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2, h + 10, f"{h:.0f}×",
                     ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(cats, fontsize=9.5)
    ax2.set_ylabel("Peak Speedup over Serial CPU (×)")
    ax2.set_ylim(0, max(int_spds + flt_spds) * 1.18)
    ax2.set_title("Project 4 Summary: Peak GPU Speedups (DRAM)")
    ax2.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig("figures/fig6_part3_memory_placement.png", dpi=300, bbox_inches="tight")
    plt.close()

make_fig1()
make_fig2()
make_fig3()
make_fig4()
make_fig5()
make_fig6()

with zipfile.ZipFile("project4_figures_final.zip", "w") as zf:
    for fname in sorted(os.listdir("figures")):
        zf.write(os.path.join("figures", fname), arcname=fname)

print("Generated all 6 final figures into project4_figures_final.zip:")
for fname in sorted(os.listdir("figures")):
    print("  -", fname)
