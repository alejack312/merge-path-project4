"""Builds slides/merge_path_deck.pptx from Koshik's talk plan (docs/Everything to Know.pdf)
and the figures in figures/. Upload the .pptx to Google Drive to convert it to Google Slides.

Usage (from the repository root):
    python scripts/build_deck.py
"""

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
OUT = ROOT / "slides" / "merge_path_deck.pptx"

# Academic muted palette: paper-white background, steel blue accent, near-black text.
BG = RGBColor(0xFA, 0xFA, 0xFA)
DARK = RGBColor(0x1C, 0x26, 0x33)
INK = RGBColor(0x1F, 0x25, 0x2D)
MUTED = RGBColor(0x5F, 0x67, 0x72)
ACCENT = RGBColor(0x2F, 0x5D, 0x8A)
TINT = RGBColor(0xE6, 0xEE, 0xF5)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEAD, BODY = "Merriweather", "Lato"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(10), Inches(5.625)
BLANK = prs.slide_layouts[6]


def slide(bg=BG):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = bg
    return s


def text(s, x, y, w, h, paras, size=16, color=INK, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, space=6):
    """paras: list of strings or (string, {overrides}) tuples. '**x**' is not parsed; use runs."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, Inches(0.05))
    for i, p in enumerate(paras):
        runs = p if isinstance(p, list) else [(p, {})] if isinstance(p, str) else [p]
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(space)
        for t, o in runs:
            r = para.add_run()
            r.text = t
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.color.rgb = o.get("color", color)
    return tb


def title(s, t, color=INK):
    text(s, 0.5, 0.3, 9.0, 0.85, [t], size=22, color=color, font=HEAD, bold=True, anchor=MSO_ANCHOR.MIDDLE)


def picture(s, name, x, y, w=None, h=None):
    iw, ih = Image.open(FIG / name).size
    if w and not h:
        h = w * ih / iw
    elif h and not w:
        w = h * iw / ih
    return s.shapes.add_picture(str(FIG / name), Inches(x), Inches(y), Inches(w), Inches(h))


def card(s, x, y, w, h, fill=TINT):
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = 0.08
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def columns(s, items, y=4.5, h=0.95):
    """Bottom row of short labelled columns under a full-width figure."""
    n = len(items)
    gap = 0.3
    w = (9.0 - gap * (n - 1)) / n
    for i, (label, body) in enumerate(items):
        x = 0.5 + i * (w + gap)
        text(s, x, y, w, h, [[(label + ". ", {"bold": True, "color": ACCENT}), (body, {})]], size=13, space=0)


def notes(s, speaker, lines):
    s.notes_slide.notes_text_frame.text = f"Speaker: {speaker}\n\n" + "\n".join(lines)


def wide_figure_slide(t, fig, cols, speaker, talk):
    s = slide()
    title(s, t)
    picture(s, fig, 0.75, 1.2, w=8.5)
    columns(s, cols, y=1.2 + 8.5 * 1280 / 3440 + 0.18)
    notes(s, speaker, talk)
    return s


# 0. Title ---------------------------------------------------------------------------------
s = slide(DARK)
text(s, 0.6, 0.6, 8.8, 1.3, ["Merge Big and Batch Sort Small"], size=36, color=WHITE, font=HEAD, bold=True)
text(s, 0.6, 1.75, 8.8, 0.5, ["GPU Merge Path (Green, McColl & Bader, 2012) across three problem sizes"],
     size=16, color=RGBColor(0xC9, 0xD6, 0xE3))
text(s, 0.6, 2.3, 8.8, 0.45, ["Koshik Seeburrun and Alejandro Jackson · Sorbonne Université, M2 HPCA · 10 December 2026"],
     size=14, color=RGBColor(0xC9, 0xD6, 0xE3))
steps = ["1  Single-block merge", "2  Batched merge, on-chip sort and streams", "3  Multi-block large merge and Thrust"]
for i, st in enumerate(steps):
    c = card(s, 0.6 + i * 2.97, 3.15, 2.77, 0.8, fill=RGBColor(0x2A, 0x38, 0x4A))
    text(s, 0.6 + i * 2.97 + 0.12, 3.15, 2.53, 0.8, [st], size=14, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.6, 4.55, 8.8, 0.5,
     ["NVIDIA L4 (sm_89, CUDA 13.0): 58 SMs · 1536 threads per SM · 100 KB shared memory per SM · 48 MB L2 · 300 GB/s DRAM"],
     size=12, color=RGBColor(0x9F, 0xB0, 0xC2))
notes(s, "Partner A", [
    "Goal in one sentence: implement and tune GPU Merge Path (Green et al., 2012) in three regimes on an NVIDIA L4.",
    "Flag the three hardware numbers that drive every design choice: 58 SMs, 1536 threads per SM, 48 MB L2."])

# 1. Part 1 -------------------------------------------------------------------------------
s = slide()
title(s, "Part 1: each thread finds its output with one diagonal binary search")
picture(s, "fig1_part1_merge_path.png", 0.5, 1.2, h=4.0)
x0 = 0.5 + 4.0 * 2121 / 1700 + 0.35
w0 = 9.5 - x0
text(s, x0, 1.25, w0, 2.6, [
    [("Geometry. ", {"bold": True, "color": ACCENT}), ("The 0/1 frontier A[y] < B[x] crosses each anti-diagonal x + y = i once, so each thread searches in O(log d).", {})],
    [("Clamped range. ", {"bold": True, "color": ACCENT}), ("a ∈ [max(0, i − |B|), min(i, |A|)] handles |A| ≠ |B|, empty arrays and ties (A wins).", {})],
    [("Memory flow. ", {"bold": True, "color": ACCENT}), ("Coalesced load into shared memory, search in registers, coalesced write of M[tidx].", {})],
], size=14, space=10)
c = card(s, x0, 4.15, w0, 0.95)
text(s, x0 + 0.15, 4.15, w0 - 0.3, 0.95, [[("11 of 11 ", {"bold": True, "size": 18, "color": ACCENT}),
     ("int and float tests pass · 2.7 µs at d = 1024", {})]], size=14, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Partner A", [
    "Point to the diagonal i = 10 on Figure 1: K = (1, 9), P = (7, 3), intersection (4, 6) gives M[10] = 11.",
    "Why shared memory: the binary search jumps randomly and would break coalescing in global memory.",
    "__syncthreads() sits outside if (tidx < d) so padded warps cannot deadlock."])

# 2. Part 2a ------------------------------------------------------------------------------
wide_figure_slide(
    "Part 2a: packing many small pairs per block keeps every SM busy",
    "fig2_part2a_batch_merge.png",
    [("Indexing", "blockDim.x / d pairs per block. gbx·d + tidx = blockIdx.x·blockDim.x + threadIdx.x keeps loads coalesced."),
     ("Occupancy", "512 or 768 threads per block fill the 1536-thread SM (238–248 GB/s). d = 1024 reaches 66.7% (207 GB/s)."),
     ("L2 cache", "Up to d = 100 the batch (≤ 40 MB) fits in the 48 MB L2 and reaches 540 GB/s.")],
    "Partner A", [
        "One block per 16-element pair would leave the SMs idle, so we pack pairs. Cite the coalescing identity.",
        "Left of Figure 2: the occupancy drop at d = 1024 (1024 / 1536 = 66.7%).",
        "Right of Figure 2: the 540 GB/s plateau while the batch fits in L2, then linear DRAM scaling from d = 128 (51.2 MB).",
        "All pairs in a batch share one |A_i| and |B_i| (the kernel's input contract)."])

# 3. Part 2b ------------------------------------------------------------------------------
wide_figure_slide(
    "Part 2b: sorting entirely in shared memory reaches 384× over std::sort",
    "fig3_part2b_sort_and_pipeline.png",
    [("On-chip sort", "One coalesced load, all ⌈log₂ d⌉ merge passes in double-buffered shared memory, one coalesced write."),
     ("Kernel", "Peak 384× (float) over CPU std::sort and 19.6 B elements/s at d = 16."),
     ("256 MB pipeline", "Pinned memory with 8 streams: 62.0 → 15.0 ms (4.1×). Mapped, one pass: 13.3 ms.")],
    "Partner A", [
        "Loading once into shared memory beats launching log2(d) separate kernels.",
        "The bumps at d = 100 and 500 come from block sizes that are not a multiple of 32.",
        "Walk down the right chart: raw unified memory faults (86.8 ms), pinned + 8 breadth-first streams 4.12×.",
        "Hook for slide 6: mapped memory wins here only because the sort crosses PCIe once. Hand over to Partner B."])

# 4. Part 3 architecture ------------------------------------------------------------------
wide_figure_slide(
    "Part 3: two kernels split a large merge evenly, and partitioning costs 0.7%",
    "fig4_part3_tuning_stages.png",
    [("Stage 1", "partitionBig_k finds P + 1 cut diagonals on 128-byte aligned chunks: exact load balance, no atomics."),
     ("Stage 2", "mergeBig_k slides a 1280-element window: 256 threads × 5 outputs, 15 KB shared, 6 blocks per SM."),
     ("Tuning", "P = 116 = 2 × 58 SMs is fastest (0.712 ms at 20M), but 58 to 348 blocks are within 1%. Odd K = 5 avoids bank conflicts.")],
    "Partner B", [
        "No synchronization between blocks inside one kernel, hence two kernels (Green et al.).",
        "Z = 256, K = 5: 6 blocks × 15 KB = 90 KB ≤ 100 KB per SM gives full occupancy; gcd(5, 32) = 1 means no bank conflicts.",
        "K = 4 and K = 5 tie at 20M because the kernel is bound by DRAM bandwidth.",
        "Right chart: stage 1 is 0.7% of runtime at 100M."])

# 5. Part 3 scaling -----------------------------------------------------------------------
wide_figure_slide(
    "Part 3: the merge scales linearly at about 240 GB/s and beats thrust::merge above 10M",
    "fig5_part3_scaling_thrust.png",
    [("Linear in d", "100M elements in 3.35 ms (int) and 3.32 ms (float): both 32-bit, both bound by DRAM bandwidth."),
     ("vs. naive", "2.4× to 2.6× faster than one global binary search per output (8.03 ms int, 8.78 ms float at 100M)."),
     ("vs. Thrust", "1.11× faster than CUB-backed thrust::merge at 100M (3.35 vs 3.71 ms), 1.02× at 10M.")],
    "Partner B", [
        "2012 vs. 2026: Green et al. beat Thrust v1.3 by 10× because Thrust had no Merge Path then. CUDA 13 Thrust uses CUB's Merge Path.",
        "At 2M to 5M the data fits in the 48 MB L2 and Thrust wins in the part3 harness: 0.056 ms against 0.081 ms at 5M. Our single-kernel Q3 sweep wins at every size (0.066 vs 0.140 ms at 4M), so name the harness if asked.",
        "CPU speedup flattens past 20M while the GPU stays linear."])

# 6. Memory placement ---------------------------------------------------------------------
wide_figure_slide(
    "Part 3: pinned memory wins end to end, while mapped memory is 186× slower for the naive merge",
    "fig6_part3_memory_placement.png",
    [("Pinned", "20M floats end to end in 13.2 ms: 2.6× faster than pageable (34.4 ms)."),
     ("Mapped", "Naive merge on mapped memory: 133 ms, because every binary-search probe crosses PCIe."),
     ("vs. Thrust", "Right chart: we lose only from 2M to 5M, where both inputs and the output fit in the 48 MB L2.")],
    "Partner B", [
        "Close the loop from slide 3: mapped memory helped the one-pass sort, and collapses under repeated uncoalesced probes.",
        "This is the course rule: use mapped memory rarely.",
        "Transition to the editor: we will now briefly walk through the key kernels in our source code."])

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print(f"wrote {OUT}")
