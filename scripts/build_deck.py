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

# Background: L4, the paper, and the techniques behind every later slide -------------------
s = slide()
title(s, "Background: Merge Path on an NVIDIA L4, and why we chose our parameters")
card(s, 0.5, 1.2, 3.75, 4.05)
spec = [
    ("58 SMs", "Part 3 block count P swept in multiples of 58."),
    ("1536 threads / SM", "Part 2: 512-thread blocks, 3 per SM. Part 3: 256 threads, 6 per SM."),
    ("100 KB shared / SM", "Part 3 window: 1280 elements = 15 KB; 6 blocks use 90 KB."),
    ("32 shared-memory banks", "Part 3: K = 5 outputs per thread; odd stride, so 32 lanes hit 32 banks."),
    ("48 MB L2", "Part 2a batches up to d = 100 (40 MB) fit in L2. Not profiled."),
    ("300 GB/s DRAM", "Merging does one compare per element moved: bandwidth-bound."),
]
text(s, 0.65, 1.28, 3.45, 0.4, [[("NVIDIA L4 (sm_89) → our choices", {"bold": True, "color": ACCENT})]], size=13, space=0)
text(s, 0.65, 1.7, 3.45, 3.5, [[(k + ". ", {"bold": True}), (v, {})] for k, v in spec], size=10.5, space=5)
concepts = [
    ("Merge Path (Green et al., 2012)", "A merge is a path through the A × B grid. Diagonal i holds output i, so one binary search on it gives a thread its start: no locks."),
    ("The paper's GPU scheme (Part 3)", "Partition (P + 1 diagonal searches, equal output per block), then each block merges through shared-memory windows. Two kernels: blocks cannot sync in one."),
    ("Shared memory", "Binary search jumps around, so we load A and B on-chip with coalesced reads, search there, then write. Part 2b runs every sort pass in shared memory."),
    ("Coalescing", "Thread k touches address k, so a warp's 32 accesses combine into few 128-byte transactions. Part 3 chunks start on 32-element boundaries."),
    ("Pinned host memory", "cudaHostAlloc pages cannot be swapped out, so the GPU copies them directly. Part 2b, 256 MB: pageable 62.0 ms, pinned 25.2 ms."),
    ("Streams", "8 streams, breadth-first: all copies in, all sorts, all copies out, so copies can overlap sorting. Part 2b: 15.0 ms, 4.1× faster than pageable."),
]
cw, ch, gx, gy = 2.5, 1.27, 0.12, 0.12
for i, (k, v) in enumerate(concepts):
    cx, cy = 4.45 + (i % 2) * (cw + gx), 1.2 + (i // 2) * (ch + gy)
    card(s, cx, cy, cw, ch, fill=WHITE).line.color.rgb = TINT
    text(s, cx + 0.08, cy + 0.05, cw - 0.16, ch - 0.1,
         [[(k, {"bold": True, "color": ACCENT})], v], size=10, space=2)
notes(s, "Koshik", [
    "Purpose: the theory every result slide relies on, said once here so the result slides can stay on the data.",
    "Left card: each L4 limit and the parameter it drove. The Part 2 and Part 3 occupancy figures (3 × 512 and 6 × 256 = 1536 threads; 6 × 15 KB = 90 KB of 100 KB) are arithmetic from the code and the device limits, not measured occupancy.",
    "P: the code sweeps P in multiples of 58 and keeps the fastest. At 20M, 58 to 348 blocks are within 1% of each other (slide on Part 3 tuning).",
    "L2: 2 × 50,000 × 100 × 4 bytes = 40 MB fits in 48 MB; at d = 128 it is 51.2 MB and does not. This is a candidate reason for throughput above 300 GB/s at small d. We did not read cache counters.",
    "Paper: Green, McColl & Bader (2012) split the GPU merge into a partitioning stage and a merging stage, as the course brief also says. Our partitionBig_k is the partitioning stage (one binary search per cut diagonal) and mergeBig_k is the windowed shared-memory merge.",
    "Pinned and streams numbers are from one L4 session of the Part 2b pipeline. Avoiding the staging copy (pinned) and overlapping copies with compute (streams) are the usual explanations. We did not trace them with Nsight Systems.",
    "All pairs in a Part 2a batch share one |A_i|, |B_i|: it extends Part 1's interface directly. Per-pair splits would need a length array and offsets in 2a only."])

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
     ("tests pass · d = 1024: 2.7 µs (1000 launches averaged), 5.1 µs (one launch alone)", {})]], size=14, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Partner A", [
    "Point to the diagonal i = 10 on Figure 1: K = (1, 9), P = (7, 3), intersection (4, 6) gives M[10] = 11.",
    "Why shared memory: the binary search jumps randomly and would break coalescing in global memory.",
    "__syncthreads() sits outside if (tidx < d) so padded warps cannot deadlock.",
    "Two protocols, same kernel: the standalone part1 averages 1000 back-to-back launches (2.7 µs at d = 1024); the unified sweep times each launch alone (5.1 µs, flat from d = 2 to 1024, in 5.12 µs timer steps). A same-session test on a Colab T4 (results/protocol_ab_t4.md) reproduced both numbers by switching the protocol only: 5.8 µs isolated against 2.7 µs back to back at d = 1024. So for Q1 the gap is the timing protocol. That test ran on a T4, not the L4."])

# 2. Part 2a ------------------------------------------------------------------------------
wide_figure_slide(
    "Part 2a: 50,000 small merges per launch",
    "fig2_part2a_l4.png",
    [("Indexing", "blockDim.x / d pairs per block. gbx·d + tidx = blockIdx.x·blockDim.x + threadIdx.x."),
     ("Result", "Effective throughput peaks near 370 GB/s at d = 64 and falls to about 175 GB/s at d = 1024 (8 logical bytes per output)."),
     ("Caveat", "Above 300 GB/s for d = 16–100. A short-burst harness read 540 GB/s; on a T4, warm-up length reproduced such a gap.")],
    "Partner A", [
        "One block per 16-element pair would leave most threads idle, so we pack blockDim.x / d pairs into a block. Cite the coalescing identity: it concerns output positions.",
        "Left of the figure: effective throughput in GB/s using 8 bytes per output element (read 4, write 4). It is a logical byte count, not a DRAM counter, so a value above 300 GB/s is possible without contradicting the datasheet.",
        "Throughput rises to about 370 GB/s at d = 64 and falls from d = 128. We saw this, we did not profile it. Candidate explanations to test: L2 reuse across the repeated launches, block size and occupancy. We have no counters for either.",
        "Discrepancy to state if asked: the Dec 6 part2 harness (mean of 200 back-to-back launches) measured 532 to 540 GB/s at d = 16 to 64 with N = 50,000. The later sweep (median of single launches) gives 333 to 373 GB/s. The kernel source is the same apart from comments and guards. For d >= 256 the later sweep is 8 to 11% slower. A same-session test on a Colab T4 (results/protocol_ab_t4.md) found that the timing protocol accounts for only 2 to 4 µs per launch, so it does not explain a 1.4x gap at d = 16 to 100. Even with the same back-to-back protocol, the unified harness was 1.4x to 1.5x slower than the standalone one there on the T4. A second T4 test (results/bisect_t4.md) changed only the warm-up length. With no warm-up the unified harness matched the standalone one at d = 16 to 128 (ratio 0.99 to 1.09). With a 3 s warm-up it was 1.3x to 1.6x slower, and the logged SM clock fell from about 1590 to about 1065 MHz at about 66 W. So the two harnesses read different GPU states: boost clock after a short burst, a power-capped sustained clock after 3 s. We did not lock the clocks, and we have not run this on the L4. Also untested: input generation and the buffers allocated.",
        "All pairs in a batch share one |A_i| and |B_i| (the kernel's input contract). Every row of this sweep was checked against std::merge."])

# 3. Part 2b ------------------------------------------------------------------------------
wide_figure_slide(
    "Part 2b: on-chip batched sort and the 256 MB pipeline",
    "fig3_part2b_l4.png",
    [("On-chip sort", "One load, all ⌈log₂ d⌉ merge passes in double-buffered shared memory, one write."),
     ("Kernel time", "Same kernel, two L4 sessions: the later is 5% (d = 1024) to 40% (d = 16) slower. T4 test: warm-up and clock state."),
     ("Pipeline", "One session, 256 MB: pageable 62.0 ms, pinned 25.2, pinned + 8 streams 15.0 (4.1×), mapped 13.3, unified faults 86.8.")],
    "Partner A", [
        "The kernel loads each array once, runs all bottom-up passes in shared memory and writes once. That is the design. We did not run a multi-launch version, so we do not report the benefit.",
        "Left chart: the same sort kernel on the same L4 in two sessions. The Dec 6 session (part2 harness) averages 200 back-to-back launches. The later session (unified sweep) times single launches after a 3 s warm-up. The later one is slower by 1.05x at d = 1024 to 1.40x at d = 16. The kernel source is identical apart from comments and guards. We have not isolated the cause. A same-session test on a Colab T4 (results/protocol_ab_t4.md) shows the timing protocol accounts for 2 to 4 µs per launch and not for this gap: with the same protocol, the unified harness was 1.3x to 1.5x slower than the standalone one at d = 16 to 100 and 5 to 7% faster at d >= 512. A second T4 test (results/bisect_t4.md) changed only the warm-up length and reproduced the gap: no warm-up matched the standalone harness at d = 16 to 128, a 3 s warm-up was 1.3x to 1.6x slower, and the SM clock fell from about 1590 to about 1065 MHz at about 66 W. We did not lock the clocks, and we have not run this on the L4.",
        "CPU comparison from the Dec 6 session (16.7M elements, serial std::sort timed with clock(), kernel time only, no copies): up to 363.8x for int and 383.7x for float, with 19.6 billion elements/s at d = 16 in the same table. Say what it is: a kernel-only ratio against one CPU thread.",
        "The step at d = 512 to 513 (0.127 to 0.146 ns per element in the later session) coincides with the block size changing from 512 to 513 threads. In the Dec 6 run, d = 100 and d = 500 are also slightly slower than their power-of-two neighbours. Partial warps and tail divergence are candidate explanations. We did not test them.",
        "Right chart (one session, every row checked against the reference, not repeated): pageable 62.0, pinned 25.2, pinned with 8 breadth-first streams 15.0, mapped 13.3, unified with prefetch 37.5, unified with page faults 86.8 ms. The large gaps are unlikely to be noise. The order of the close pair (mapped 13.3, streams 15.0) was not rechecked: in Part 3, the mapped and pinned order flipped between two L4 sessions. Overlap of copies with compute and avoiding the staging copy are the usual explanations. We did not trace them with Nsight Systems.",
        "Hand over to Partner B."])

# 4. Part 3 architecture ------------------------------------------------------------------
wide_figure_slide(
    "Part 3: two kernels, and partitioning costs 0.7% at 100M",
    "fig4_part3_tuning_stages.png",
    [("Stage 1", "partitionBig_k finds P + 1 cut diagonals on 32-element-aligned chunks: equal output chunks, no atomics."),
     ("Stage 2", "mergeBig_k: 1280-element window, 256 threads × 5 outputs, 15 KB shared, up to 6 blocks/SM (computed)."),
     ("Tuning", "P = 116 is fastest (0.712 ms at 20M), but 58 to 348 blocks are within 1%. K = 5 is odd: gcd(5, 32) = 1.")],
    "Partner B", [
        "No synchronization between blocks inside one kernel, hence two kernels (Green et al.).",
        "Z = 256, K = 5: 6 blocks × 15 KB = 90 KB fits in 100 KB, and 6 × 256 = 1536 threads. That is arithmetic from the code and the device limits. We did not measure achieved occupancy.",
        "gcd(5, 32) = 1 means the 32 lanes of a warp store to 32 different banks by the index formula. We did not read a bank-conflict counter.",
        "K = 4 and K = 5 give 0.7065 and 0.7152 ms at 20M with P = 232, a 1.2% difference. We did not measure the reason, and raw repeats are not saved, so we do not rank them.",
        "Right chart: stage 1 is about 0.7% of the time at 100M. Q: why P + 1 cuts? Each of P blocks needs a start and an end."])

# 5. Part 3 scaling -----------------------------------------------------------------------
wide_figure_slide(
    "Part 3: linear scaling at about 240 GB/s, ahead of thrust::merge in the checked sweep",
    "fig5_part3_scaling_thrust.png",
    [("Linear in d", "100M elements in 3.35 ms (int) and 3.32 ms (float): both 32-bit types take the same time."),
     ("vs. naive", "2.4× to 2.6× faster than one global binary search per output (8.0 ms int, 8.8 ms float at 100M)."),
     ("vs. Thrust", "Checked sweep: 1.10× at 100M (3.45 vs 3.81 ms), 1.27× at 10M. Ahead at all 16 sizes tested.")],
    "Partner B", [
        "2012 vs. 2026: Green et al. report beating Thrust of that time by about 10×. We have not inspected which algorithm the installed CUDA 13 Thrust dispatches to, so we do not claim it uses Merge Path.",
        "The Thrust comparison on this slide comes from the unified sweep (check_and_time), which compares both outputs with std::merge on every row and uses 20 median launches. It was run twice (forward and reverse order): the ratio is 1.09 to 1.11 from 67M up.",
        "The separate part3 harness measured Thrust faster at 2M and 5M (0.056 against 0.081 ms at 5M). It did not check Thrust's output when the L4 numbers were taken; a check was added afterwards and run on a T4 only (results/thrust_check_t4.md): Thrust matched std::merge at all 22 scaling rows, int and float. The two harnesses use different timing and block counts, so name the harness if asked. We did not isolate the reason for the disagreement.",
        "The T4 unified sweep, taken on a different commit and block count, has Thrust ahead at 100M. We report that as an observation and do not diagnose it."])

# 6. Memory placement ---------------------------------------------------------------------
wide_figure_slide(
    "Part 3: mapped and pinned traded places between runs; naive on mapped memory was 114× slower",
    "fig6_part3_memory_placement.png",
    [("Host-resident", "20M floats with transfers. Run 2: mapped 11.3, pinned 13.2, pageable 34.4 ms. Run 1: 15.8, 13.3, 42.7."),
     ("Naive kernel", "mapped vs resident: 133 vs 1.16 ms (114×); run 1: 166×. Cause untested."),
     ("vs. Thrust", "Right: Thrust ahead at 2M and 5M in this harness. The checked unified sweep has ours ahead everywhere.")],
    "Partner B", [
        "The chart is run 2 (the L4 run after the Dec 6 one): mapped 11.255 ms, pinned 13.227 ms, pageable 34.442 ms for the same two-stage merge. Run 1 (Dec 6 notebook): mapped 15.754, pinned 13.267, pageable 42.738 ms. The kernels are identical between the runs, yet mapped and pinned swapped places and pageable moved by 19%. So do not claim that either wins. Say that host-memory timings varied between sessions by up to about 30%, and that we did not find out why.",
        "The 114× compares the same naive kernel on resident and on mapped memory (1.163 against 132.885 ms). Run 1 gave 192.142 against 1.155 ms (166×). The 265× and 186× figures compare naive-mapped with two-stage-resident, which changes both the algorithm and the placement, so we do not use them.",
        "We did not measure PCIe traffic or per-probe latency. Say: the gap is consistent with host-memory access, and we did not isolate it.",
        "Each mode checks its output against the reference. The mapped and pinned modes reuse one host buffer, so a stale correct value could pass in principle. Say so if asked.",
        "Transition to the editor: we will now briefly walk through the key kernels in our source code."])

# 7. Thank you / questions ----------------------------------------------------------------
s = slide(DARK)
text(s, 0.6, 1.7, 8.8, 1.1, ["Thank you"], size=40, color=WHITE, font=HEAD, bold=True, align=PP_ALIGN.CENTER)
text(s, 0.6, 2.8, 8.8, 0.6, ["Questions?"], size=24, color=RGBColor(0xC9, 0xD6, 0xE3), align=PP_ALIGN.CENTER)
text(s, 0.6, 4.55, 8.8, 0.5, ["Koshik Seeburrun and Alejandro Jackson · Sorbonne Université, M2 HPCA"],
     size=14, color=RGBColor(0x9F, 0xB0, 0xC2), align=PP_ALIGN.CENTER)
notes(s, "Both", ["Q&A: whoever spoke less takes the first question."])

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print(f"wrote {OUT}")
