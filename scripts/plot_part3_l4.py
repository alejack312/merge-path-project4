"""Rebuild the Part 3 deck figures (fig4, fig5, fig6) from the L4 run log.

Reads results/l4/part3_l4.log, writes the parsed tables as CSVs into results/l4/,
then draws fig4 and fig5 with the plotting code from src/generate_plots.py and a
Part 3 only fig6. Part 2 was not rerun on the L4, so fig6 no longer shows the
project-wide speedup panel. Its right panel shows two-stage versus Thrust instead.

Run from the repository root: python scripts/plot_part3_l4.py
"""
import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "results/l4/part3_l4.log"
OUT = ROOT / "results/l4"
FIG = ROOT / "figures"


def parse_log():
    tune, scal, mem = [], [], {}
    kind = None
    for line in LOG.read_text(encoding="utf-8").splitlines():
        if "EXPERIMENT 1" in line:
            kind = "tune"
        elif "EXPERIMENT 2" in line:
            kind = "int" if "TYPE: int" in line else "float"
        elif "EXPERIMENT 3" in line:
            kind = "mem"
        cells = [c.strip() for c in line.split("|")]
        if kind == "tune" and re.match(r"^\d+x$", cells[0]):
            num = [float(c.split()[0]) for c in cells[1:]]
            tune.append(dict(mult_sm=int(cells[0][:-1]), blocks=int(num[0]), k4_total_ms=num[1],
                             k5_part_ms=num[2], k5_merge_ms=num[3], k5_total_ms=num[4], k5_gbs=num[5]))
        elif kind in ("int", "float") and cells[0].isdigit():
            n = [float(c.rstrip("x")) for c in cells[1:9]]
            scal.append(dict(type=kind, d=int(cells[0]), cpu_ms=n[0], naive_ms=n[1], part_ms=n[2],
                             merge_ms=n[3], twostage_ms=n[4], thrust_ms=n[5], gbs=n[6],
                             vs_thrust=n[7], speedup_cpu=n[0] / n[4]))
        elif kind == "mem" and re.match(r"^\d\. ", cells[0]):
            mem[cells[0]] = float(cells[1])
    names = {"1": "twostage_vram_kernel", "2": "twostage_pageable_e2e", "3": "twostage_pinned_e2e",
             "4": "twostage_mapped", "5": "naive_vram_kernel", "6": "naive_mapped"}
    mem_rows = [dict(mode=names[k[0]], time_ms=v) for k, v in mem.items()]
    return pd.DataFrame(tune), pd.DataFrame(scal), pd.DataFrame(mem_rows)


def load_plot_functions():
    """Pull make_fig4 and make_fig5 out of src/generate_plots.py without running its main block."""
    src = (ROOT / "src/generate_plots.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.Assign))
            or (isinstance(n, ast.Expr) and "rcParams" in ast.unparse(n))
            or (isinstance(n, ast.FunctionDef) and n.name in ("make_fig4", "make_fig5"))]
    code = ast.unparse(ast.Module(body=keep, type_ignores=[]))
    code = code.replace("'part3_block_tuning.csv'", repr(str(OUT / "part3_block_tuning_l4.csv")))
    code = code.replace("'part3_scaling.csv'", repr(str(OUT / "part3_scaling_l4.csv")))
    code = code.replace("'figures/", repr(str(FIG))[:-1] + "/")
    # The original annotation hard-codes the guide's best P (4 x 58 SMs).
    code = code.replace("(4×58 SMs, ", "({int(tune.loc[best_idx, 'mult_sm'])}×58 SMs, ")
    ns = {}
    exec(code, ns)
    return ns


def make_fig6(scal, mem, colors):
    C_GREEN, C_BLUE, C_PURPLE, C_ORANGE, C_GRAY, C_RED = colors
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), dpi=300)

    labels = ["Two-Stage\n(VRAM)", "Naive\n(VRAM)", "Two-Stage\n(Pinned E2E)",
              "Two-Stage\n(Mapped)", "Two-Stage\n(Pageable E2E)", "Naive\n(Mapped!)"]
    order = ["twostage_vram_kernel", "naive_vram_kernel", "twostage_pinned_e2e",
             "twostage_mapped", "twostage_pageable_e2e", "naive_mapped"]
    vals = [mem.loc[mem["mode"] == m, "time_ms"].values[0] for m in order]
    xb = np.arange(len(order))
    ax1.bar(xb, vals, color=[C_GREEN, C_BLUE, C_PURPLE, C_ORANGE, C_GRAY, C_RED], width=0.62)
    ax1.set_yscale("log")
    for i, v in enumerate(vals):
        ax1.text(i, v * 1.15, f"{v:.1f}" if v >= 1 else f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    slowdown = vals[5] / vals[1]  # same naive kernel: mapped vs resident
    ax1.annotate(f"{slowdown:.0f}× slower than the\nsame naive kernel in VRAM", xy=(5, vals[5]), xytext=(2.0, 120),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.5),
                 fontsize=9.2, fontweight="bold", color=C_RED)
    ax1.text(0.03, 0.94, f"Pinned E2E is {vals[4] / vals[2]:.2f}× faster\nthan Pageable E2E",
             transform=ax1.transAxes, ha="left", va="top", fontsize=8.8, fontweight="bold", color=C_PURPLE,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#f5f3ff", edgecolor=C_PURPLE, lw=0.8))
    ax1.set_xticks(xb)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylabel("Execution Time (ms, log scale)")
    ax1.set_ylim(0.3, 520)
    ax1.set_title("Part 3: Memory Placement (Large Merge, 20M floats)")

    for t, c, mk in (("int", C_BLUE, "o-"), ("float", C_GREEN, "s--")):
        s = scal[scal["type"] == t]
        ax2.plot(s["d"] / 1e6, s["vs_thrust"], mk, color=c, lw=2.2, label=t)
    ax2.axhline(1.0, color=C_GRAY, lw=1.2)
    ax2.axvspan(1.5, 7, color=C_ORANGE, alpha=0.12)
    ax2.text(3.2, 1.33, "Thrust faster\nat 2M and 5M", ha="center", fontsize=8.8, color=C_ORANGE, fontweight="bold")
    ax2.set_xscale("log")
    ax2.set_xlabel("Total Merged Size d (Millions, log scale)")
    ax2.set_ylabel("Thrust time / two-stage time (×)")
    ax2.set_ylim(0.5, 1.5)
    ax2.set_title("Part 3: Two-Stage vs. thrust::merge (above 1 = ours faster)")
    ax2.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(FIG / "fig6_part3_memory_placement.png", dpi=300, bbox_inches="tight")
    plt.close()


def main():
    tune, scal, mem = parse_log()
    assert len(tune) == 11 and len(scal) == 22 and len(mem) == 6, (len(tune), len(scal), len(mem))
    tune.to_csv(OUT / "part3_block_tuning_l4.csv", index=False)
    scal.to_csv(OUT / "part3_scaling_l4.csv", index=False)
    mem.to_csv(OUT / "part3_memory_placement_l4.csv", index=False)
    ns = load_plot_functions()
    ns["make_fig4"]()
    ns["make_fig5"]()
    make_fig6(scal, mem, [ns[k] for k in ("C_GREEN", "C_BLUE", "C_PURPLE", "C_ORANGE", "C_GRAY", "C_RED")])
    print("wrote fig4, fig5, fig6 from", LOG.relative_to(ROOT))


if __name__ == "__main__":
    main()
