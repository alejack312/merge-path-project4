"""Slide 4 figure: Q2b kernel time from two harnesses on the L4, and the 256 MB pipeline.

Left panel, same sort kernel, N = 50,000 int arrays, two sessions:
  - results/l4/sweep_q2b_l4.csv: check_and_time, 3 s warm-up, median of 20 launches,
    each launch timed alone (forward and reverse pass, band = the two passes).
  - src/Project_4.ipynb output (Dec 6 run): part2 harness, 1 warm-up launch, then the
    mean of 200 back-to-back launches inside one event interval (mode fixed_N_50k, int).
Right panel: the six-strategy 256 MB pipeline table from the same notebook output
(one session, not repeated).

Usage (from the repository root):
    python scripts/plot_part2b_slide.py
Writes figures/fig3_part2b_l4.png at the 3440 x 1280 aspect ratio build_deck.py expects.
"""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NB = ROOT / "src" / "Project_4.ipynb"
ORANGE, GREY, BLUE = "#D9822B", "#555555", "#2F5D8A"


def notebook_text():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    return "".join("".join(o.get("text", [])) for c in nb["cells"] for o in c.get("outputs", []))


def old_q2b_n50k(text):
    """d -> sort ms for 'MODE: fixed_N_50k | TYPE: int' (columns: d N TPB Blocks Merge ... Sort(ms) ...)."""
    block = text.split("MODE: fixed_N_50k | TYPE: int", 1)[1].split("PART 2b END-TO-END", 1)[0]
    rows = {}
    for line in block.splitlines():
        cells = [c.strip() for c in line.split("|")]
        if len(cells) == 11 and cells[0].isdigit():
            assert cells[-1] == "PASS", line
            rows[int(cells[0])] = float(cells[7])
    assert len(rows) == 10, rows
    return rows


def old_pipeline(text):
    block = text.split("PART 2b END-TO-END PIPELINE", 1)[1]
    out = []
    for m in re.finditer(r"^\d\. (.+?)\s+\|\s+([\d.]+)\s+\|\s+[\d.]+\s+\|\s+([\d.]+)x\s+\|\s+(PASS|FAIL)", block, re.M):
        assert m.group(4) == "PASS"
        out.append((m.group(1).strip(), float(m.group(2)), float(m.group(3))))
    assert len(out) == 6, out
    return out


text = notebook_text()
old = old_q2b_n50k(text)
pipe = old_pipeline(text)

new = pd.read_csv(ROOT / "results" / "l4" / "sweep_q2b_l4.csv", comment="#")
assert (new["correct"] == 1).all()
g = new.groupby("d")["median_ms"].agg(["mean", "min", "max"]).reset_index()
N = 50000
ns = lambda ms, d: ms * 1e6 / (N * d)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 10 * 1280 / 3440), dpi=344,
                               gridspec_kw={"width_ratios": [1, 1.05]})
ax1.fill_between(g["d"], ns(g["min"], g["d"]), ns(g["max"], g["d"]), color=ORANGE, alpha=0.2, linewidth=0)
ax1.plot(g["d"], ns(g["mean"], g["d"]), color=ORANGE, marker="s", linewidth=2,
         label="later session: median of 20 single launches")
ds = sorted(old)
ax1.plot(ds, [ns(old[d], d) for d in ds], color=GREY, marker="o", linestyle="--", linewidth=1.6,
         label="Dec 6 session: mean of 200 back-to-back launches")
ax1.set_xscale("log", base=2)
ax1.set_ylim(0, None)
ax1.set_xlabel("d (array size), N = 50,000 arrays")
ax1.set_ylabel("time per element (ns)")
ax1.set_title("Q2b kernel, same code, two sessions", fontsize=10, fontweight="bold", loc="left")
ax1.legend(fontsize=6.5, loc="upper left", frameon=False)
ax1.grid(color="#DDDDDD")

names = {"Pageable + Sync (Default)": "Pageable + sync", "Pinned (Locked) + Sync": "Pinned + sync",
         "Pinned + 8 Streams (Breadth-First)": "Pinned + 8 streams", "Unified Memory (On-Demand Faults)": "Unified (faults)",
         "Unified Memory + PrefetchAsync": "Unified + prefetch", "Mapped / Zero-Copy (Single-Pass)": "Mapped (zero-copy)"}
pipe = sorted(pipe, key=lambda r: -r[1])
labels = [names[r[0]] for r in pipe]
vals = [r[1] for r in pipe]
bars = ax2.barh(labels, vals, color=BLUE, height=0.6)
for b, (_, ms, sp) in zip(bars, pipe):
    ax2.text(ms + 1.2, b.get_y() + b.get_height() / 2, f"{ms:.1f} ms ({sp:.2f}×)", va="center", fontsize=7)
ax2.set_xlim(0, 118)
ax2.set_xlabel("end-to-end ms, d = 1024, N = 32,768 floats; × vs pageable")
ax2.set_axisbelow(True)
ax2.set_title("256 MB pipeline (one session)", fontsize=10, fontweight="bold", loc="left")
ax2.grid(axis="x", color="#DDDDDD")
for a in (ax1, ax2):
    for side in ("top", "right"):
        a.spines[side].set_visible(False)
    a.tick_params(labelsize=7)
fig.text(0.01, 0.01, "NVIDIA L4. Left band: forward and reverse passes of the later session. All rows verified against std::sort. "
         "Right: from the Dec 6 notebook output (src/Project_4.ipynb), every row PASS, not repeated.", fontsize=5.5, color=GREY)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(ROOT / "figures" / "fig3_part2b_l4.png")
print("wrote figures/fig3_part2b_l4.png")
