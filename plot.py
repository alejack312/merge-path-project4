#!/usr/bin/env python3
"""Slide-ready plots for the Merge Path timing sweeps (Q1, Q2a, Q2b, Q3).

Usage:
  python plot.py [csv] [--out DIR]   one CSV (default results/q2a_sweep_t4_warm.csv)
  python plot.py DIR [--out DIR]     a results directory: q1/q2a/q2b/q3/baselines/STATUS.csv

Lines starting with '#' are comments; a '# GPU:' line names the GPU in the titles.

The kind of a CSV is decided by its columns: partition_ms means Q3, N means a
batch kernel (Q2a/Q2b), anything else is Q1. Rows sharing (N, d) or d are
repeated passes (forward, reverse, ...): the line is their median, the band is
min..max. Passes are ordered by unix_ms when that column exists, else by row
order (Q1 has no unix_ms).

Directory mode requires a valid verified=1 row in STATUS.csv and a timing CSV
for each kernel it plots. Otherwise it writes a placeholder. Q3 rows with correct=0 are
dropped with a warning. Library baselines (baselines.csv) are dashed grey curves.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Okabe-Ito (colorblind-safe); marker + linestyle also vary so color is never the only cue.
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
STYLES = ["-", "--", "-.", ":", "-", "--"]
BASELINE_COLOR = "#555555"   # dark grey: 7.5:1 on white
KERNELS = ["q1", "q2a", "q2b", "q3"]
BASELINE_LABEL = {"q3": "thrust::merge (library baseline)",
                  "q2b": "cub::DeviceSegmentedSort (library baseline)"}
BASELINE_NAME = {"q3": "thrust_merge", "q2b": "cub_segsort"}
# Q3 stages: (column, label, style index). naive is dashed so it differs by more than colour.
Q3_STAGES = [("partition_ms", "partition (partition_k)", 0),
             ("merge_ms", "merge (mergeLarge_k)", 2),
             ("total_ms", "total (partition + merge)", 4),
             ("naive_ms", "naive single-index merge", 1)]

plt.rcParams.update({"font.size": 16, "axes.titlesize": 20, "axes.labelsize": 18,
                     "legend.fontsize": 15, "xtick.labelsize": 15, "ytick.labelsize": 15,
                     "axes.grid": True, "grid.alpha": 0.3, "lines.linewidth": 2.5,
                     "lines.markersize": 9})


def read_header_note(path):
    """First '# GPU:' comment line, used in the plot title."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("# GPU:"):
                return line[6:].split(",")[0].strip()
    return ""


def detect_kind(df):
    """'q3', 'batch' or 'q1', from the columns alone (never requires unix_ms)."""
    cols = set(df.columns)
    if "partition_ms" in cols:
        return "q3"
    if "N" in cols:
        return "batch"
    return "q1"


def add_pass_index(df, keys):
    """Adds a 'pass' column (0, 1, ...) per group of keys.

    Order is unix_ms when present, else file row order (Q1 has no unix_ms).
    """
    df = df.reset_index(drop=True)
    df["_row"] = range(len(df))
    order = ["unix_ms", "_row"] if "unix_ms" in df.columns else ["_row"]
    df = df.sort_values(order, kind="stable")
    df["pass"] = df.groupby(keys).cumcount()
    return df.sort_values("_row").drop(columns="_row")


def summarize(df, ycol, keys=("N", "d")):
    g = df.groupby(list(keys))[ycol].agg(["median", "min", "max", "count"]).reset_index()
    return g


def _finish(fig, ax, xlabel, ylabel, title, out_path):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _band_line(ax, x, stats, k, label, linestyle=None):
    ax.fill_between(x, stats["min"], stats["max"], color=COLORS[k], alpha=0.25, linewidth=0)
    ax.plot(x, stats["median"], color=COLORS[k], marker=MARKERS[k],
            linestyle=linestyle or STYLES[k], label=label)


def _plot_baseline(ax, baseline, ycol, n=None):
    """Dashed grey library curve, drawn behind the kernels. Filtered to N = n when given."""
    if baseline is None or baseline.empty or ycol not in baseline.columns:
        return
    b = baseline
    if n is not None and "N" in b.columns:
        b = b[b["N"] == n]
        if b.empty:
            print(f"notice: no baseline row with N = {n}; baseline curve omitted")
            return
    s = summarize(b, ycol, keys=("d",)).sort_values("d")
    name = str(b["baseline"].iloc[0]) if "baseline" in b.columns else ""
    label = next((v for k, v in BASELINE_LABEL.items() if BASELINE_NAME[k] == name),
                 "library baseline")
    ax.plot(s["d"], s["median"], color=BASELINE_COLOR, marker="x", linestyle="--",
            label=label, zorder=1)


def annotate_513(ax, df, ycol, text_at=(0.30, 0.55)):
    """Marks the d = 512 -> 513 step (threads per block jumps; one pair per block)."""
    if not {512, 513} <= set(df["d"]):
        return
    med = df.groupby("d")["ns_per_elem"].median() if "ns_per_elem" in df.columns else None
    y = df[df["d"] == 513][ycol].median()
    pct = ""
    if med is not None and med[512] > 0:
        pct = f", {100 * (med[513] / med[512] - 1):+.0f}% ns/elem vs d=512"
    ax.annotate(f"d = 513: one pair per block{pct}\n(see TIMING_NOTES)",
                xy=(513, y), xytext=text_at, textcoords="axes fraction",
                fontsize=13, arrowprops={"arrowstyle": "->", "color": "black"})


def make_plot(df, ycol, ylabel, title, out_path, log_y, baseline=None):
    """Batch kernels (Q2a/Q2b): one line per N, median line with min-max band."""
    fig, ax = plt.subplots(figsize=(11, 6.5))
    stats = summarize(df, ycol)
    for i, (n, g) in enumerate(stats.groupby("N")):
        g = g.sort_values("d")
        k = i % len(COLORS)
        reps = int(g["count"].max())
        _band_line(ax, g["d"], g, k, f"N = {n} ({reps} passes, median; band = min-max)")
        _plot_baseline(ax, baseline, ycol, n=n)
    # Empty corner: upper left on the log time plot, middle on the ns/elem plot.
    annotate_513(ax, df, ycol, text_at=(0.04, 0.86) if log_y else (0.30, 0.55))
    ax.set_xscale("log", base=2)
    if log_y:
        ax.set_yscale("log")
    _finish(fig, ax, "d (elements per merged pair, log scale)", ylabel, title, out_path)


def drop_incorrect(df, name):
    """Drops rows with correct=0, printing a warning."""
    if "correct" not in df.columns:
        return df
    bad = df["correct"] == 0
    if bad.any():
        print(f"warning: {name}: dropped {int(bad.sum())} row(s) with correct=0 "
              f"(d = {sorted(df.loc[bad, 'd'].unique().tolist())})")
    return df[~bad]


def make_q3_plot(df, title, out_path, baseline=None):
    """Q3: partition, merge, total and naive vs d on log-log axes."""
    df = drop_incorrect(df, "q3")
    fig, ax = plt.subplots(figsize=(11, 6.5))
    for col, label, k in Q3_STAGES:
        if col not in df.columns:
            continue
        s = summarize(df, col, keys=("d",)).sort_values("d")
        reps = int(s["count"].max()) if len(s) else 0
        _band_line(ax, s["d"], s, k, f"{label} ({reps} passes)", linestyle=STYLES[k])
    _plot_baseline(ax, baseline, "median_ms")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    _finish(fig, ax, "d = |A| + |B| (log scale)", "Time (ms, log scale)", title, out_path)


def make_q1_plot(df, title, out_path):
    """Q1: single block, a few d values; median time per d as points."""
    fig, ax = plt.subplots(figsize=(11, 6.5))
    s = summarize(df, "median_ms", keys=("d",)).sort_values("d")
    reps = int(s["count"].max()) if len(s) else 0
    _band_line(ax, s["d"], s, 0, f"Q1 single-block merge ({reps} passes)")
    ax.set_xscale("log", base=2)
    _finish(fig, ax, "d = |A| + |B| (log scale)", "Kernel time (ms)", title, out_path)


def make_placeholder(kernel, reason, out_path):
    """Figure slot for a kernel that is not plotted, saying why."""
    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.axis("off")
    ax.text(0.5, 0.5, f"{kernel.upper()}: not verified - not plotted\n({reason})",
            ha="center", va="center", fontsize=22)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"notice: {kernel}: {reason}; wrote placeholder {out_path}")


def load_csv(path):
    df = pd.read_csv(path, comment="#")
    return df, read_header_note(path)


def read_status(directory):
    """Read explicit verification records. Missing or invalid records confer no status."""
    p = Path(directory) / "STATUS.csv"
    try:
        with p.open(encoding="utf-8-sig", newline="") as f:
            rows = (row for row in csv.reader(f, strict=True)
                    if row and not row[0].lstrip().startswith("#"))
            header = next(rows, [])
            if not {"kernel", "verified"} <= set(header) or len(header) != len(set(header)):
                raise ValueError("expected unique columns including kernel and verified")
            kernel_col = header.index("kernel")
            verified_col = header.index("verified")
            status, seen = {}, set()
            for row in rows:
                if len(row) != len(header):
                    raise ValueError("row has a different number of fields than the header")
                kernel, verified = row[kernel_col].strip(), row[verified_col].strip()
                if kernel not in KERNELS:
                    continue
                if kernel in seen or verified not in {"0", "1"}:
                    print(f"warning: {p}: invalid or duplicate verification row for {kernel}")
                    status.pop(kernel, None)
                else:
                    status[kernel] = verified == "1"
                seen.add(kernel)
            return status
    except (OSError, ValueError, csv.Error) as err:
        print(f"warning: {p}: {err}. Kernels are unverified.")
        return {}


def plot_csv(csv, out, baseline=None, kernel=None):
    """Plots one CSV by its kind; returns the written paths."""
    df, gpu = load_csv(csv)
    suffix = f" ({gpu})" if gpu else ""
    kind = detect_kind(df)
    stem = Path(csv).stem
    paths = []
    if kind == "batch":
        need = {"d", "N", "median_ms", "ns_per_elem"}
        if not need <= set(df.columns):
            raise SystemExit(f"{csv}: missing columns {sorted(need - set(df.columns))}")
        df = add_pass_index(df, ["N", "d"])
        name = "Batch sort" if kernel == "q2b" else "Batch merge"
        p1 = out / f"{stem}_time_vs_d.png"
        p2 = out / f"{stem}_ns_per_elem_vs_d.png"
        make_plot(df, "median_ms", "Kernel time (ms)",
                  f"{name}: kernel time vs d{suffix}", p1, log_y=True, baseline=baseline)
        make_plot(df, "ns_per_elem", "Time per element (ns / element)",
                  f"{name}: ns per element vs d{suffix}", p2, log_y=False, baseline=baseline)
        paths += [p1, p2]
    elif kind == "q3":
        df = add_pass_index(df, ["d"])
        p = out / f"{stem}_stages_vs_d.png"
        make_q3_plot(df, f"Large merge: stage times vs d{suffix}", p, baseline=baseline)
        paths.append(p)
    else:
        df = add_pass_index(df, ["d"])
        p = out / f"{stem}_time_vs_d.png"
        make_q1_plot(df, f"Single-block merge: time vs d{suffix}", p)
        paths.append(p)
    return paths


# ---- effective bandwidth (GB/s) and summary.md ----

BYTES_PER_ELEM = 8   # one 4-byte int read + one written per output element (minimum traffic)
T4_SPEC_GBPS = 320   # Tesla T4 datasheet memory bandwidth: a spec line, never the reference
CONVENTION = ("Effective GB/s = 8 B x elements / time (one 4-byte int read + one written per "
              "element; partition search and shared-memory staging not counted). "
              "Elements = N x d (batch) or d (Q3, total_ms). "
              "memcpy GB/s = 2 x bytes / time (read + write).")
SORT_NOTE = ("Q2b is a sort: it touches each element more than once, so 8 B/element "
             "under-reports its real traffic.")
# kernel -> (elements function, time column used for GB/s)
GBPS_SPEC = {"q2a": (lambda df: df["N"] * df["d"], "median_ms"),
             "q2b": (lambda df: df["N"] * df["d"], "median_ms"),
             "q3": (lambda df: df["d"], "total_ms")}


def gbps(elements, ms):
    """Effective GB/s for `elements` outputs in `ms` milliseconds (8 B per element)."""
    return BYTES_PER_ELEM * elements / (ms * 1e6)


def add_gbps(df, kernel):
    elems, tcol = GBPS_SPEC[kernel]
    df = df.copy()
    df["gbps"] = gbps(elems(df), df[tcol])
    return df


def memcpy_plateau_gbps(baselines):
    """Measured D2D memcpy GB/s at the largest buffer (2 x bytes / median), or None."""
    if baselines is None or "baseline" not in baselines.columns:
        return None
    m = baselines[baselines["baseline"] == "memcpy_d2d"]
    if m.empty:
        return None
    big = m[m["d"] == m["d"].max()]
    return 2 * float(big["d"].iloc[0]) / (float(big["median_ms"].median()) * 1e6)


def baseline_gbps(base, kernel):
    """Library baseline rows with a gbps column, elements counted as for the kernel."""
    if base is None or base.empty:
        return None
    b = base.copy()
    elems = b["N"] * b["d"] if kernel == "q2b" else b["d"]
    b["gbps"] = gbps(elems, b["median_ms"])
    return b


def make_gbps_figure(frames, memcpy, gpu, out_path):
    """One panel per kernel (q2a, q2b, q3), shared y-scale, memcpy reference line.

    frames: {kernel: (df_with_gbps, baseline_with_gbps_or_None)}
    """
    ks = [k for k in ("q2a", "q2b", "q3") if k in frames]
    fig, axes = plt.subplots(1, len(ks), figsize=(7 * len(ks), 7), sharey=True, squeeze=False)
    for ax, k in zip(axes[0], ks):
        df, base = frames[k]
        keys = ("N", "d") if "N" in df.columns and k != "q3" else ("d",)
        s = summarize(df, "gbps", keys=keys)
        groups = s.groupby("N") if "N" in keys else [(None, s)]
        for i, (n, g) in enumerate(groups):
            g = g.sort_values("d")
            label = f"{k.upper()}" + (f" N = {n}" if n is not None else "")
            _band_line(ax, g["d"], g, i % len(COLORS), label)
            if base is not None:
                b = base if n is None else base[base["N"] == n]
                if not b.empty:
                    bs = summarize(b, "gbps", keys=("d",)).sort_values("d")
                    ax.plot(bs["d"], bs["median"], color=BASELINE_COLOR, marker="x",
                            linestyle="--", label=BASELINE_LABEL.get(k, "library baseline"),
                            zorder=1)
        if memcpy is not None:
            ax.axhline(memcpy, color="black", linestyle="-.", linewidth=2,
                       label=f"device-to-device memcpy (measured) {memcpy:.0f} GB/s")
        if "T4" in gpu:
            ax.axhline(T4_SPEC_GBPS, color=BASELINE_COLOR, linestyle=":", linewidth=2,
                       label=f"T4 datasheet {T4_SPEC_GBPS} GB/s (spec, not measured)")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("d (log scale)")
        ax.set_title(k.upper())
        ax.legend(loc="center", fontsize=11)   # middle band is empty: data sit low, memcpy line high
    axes[0][0].set_ylabel("Effective GB/s")
    note = CONVENTION + (" " + SORT_NOTE if "q2b" in ks else "")
    fig.suptitle(f"Effective bandwidth vs d{f' ({gpu})' if gpu else ''}")
    fig.text(0.01, 0.01, note, fontsize=10, wrap=True)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def read_passes(directory):
    """PASSES= from session.txt (the number of sweep passes asked for); 3 if absent."""
    p = Path(directory) / "session.txt"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.startswith("PASSES="):
                return int(line.split("=", 1)[1].strip())
    return 3


def _md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def kernel_summary_rows(k, df, base, memcpy, passes):
    """Rows of the summary.md table for kernel k (medians over passes)."""
    keys = ["N", "d"] if k in ("q2a", "q2b") else ["d"]
    tcol = GBPS_SPEC[k][1]
    nscol = "ns_per_elem_total" if k == "q3" else "ns_per_elem"
    cols = [tcol, nscol, "gbps"] + (["partition_ms", "merge_ms", "naive_ms"] if k == "q3" else [])
    g = df.groupby(keys)
    med = g[cols].median()
    cnt = g[tcol].count()
    bmed = None
    if base is not None and not base.empty:
        bkeys = keys if k == "q2b" else ["d"]
        bmed = base.groupby(bkeys)["median_ms"].median()
    rows = []
    for key, r in med.iterrows():
        key = key if isinstance(key, tuple) else (key,)
        row = [f"{int(v)}" for v in key]
        row += [f"{r[tcol]:.4f}", f"{r[nscol]:.4f}", f"{r['gbps']:.1f}",
                f"{100 * r['gbps'] / memcpy:.0f}%" if memcpy else "n/a"]
        if k == "q3":
            row += [f"{r['partition_ms']:.4f}", f"{r['merge_ms']:.4f}", f"{r['naive_ms']:.4f}",
                    f"{r['naive_ms'] / r[tcol]:.2f}x"]
        if k in BASELINE_NAME:
            bk = key if k == "q2b" else (key[-1],)
            bk = bk if len(bk) > 1 else bk[0]
            lib = bmed.get(bk) if bmed is not None else None
            row.append(f"{lib / r[tcol]:.2f}x" if lib is not None else "n/a")
        n = int(cnt.loc[key if len(key) > 1 else key[0]])
        row.append(f"{n}" + ("" if n >= passes else f" (FEWER THAN {passes})"))
        rows.append(row)
    header = keys + ["total ms" if k == "q3" else "median ms", "ns/elem", "GB/s", "% of memcpy"]
    if k == "q3":
        header += ["partition_ms", "merge_ms", "naive_ms", "speedup vs naive"]
    if k in BASELINE_NAME:
        header.append("speedup vs library")
    header.append("passes")
    return header, rows


def write_summary(directory, out, status, frames, memcpy, gpu):
    """results summary.md: one table per plotted kernel plus the STATUS table."""
    passes = read_passes(directory)
    parts = [f"# Results summary{f' ({gpu})' if gpu else ''}", "",
             "Generated by plot.py from the CSVs in this directory; copy numbers from here.", "",
             f"Convention: {CONVENTION}", "", SORT_NOTE, "",
             f"Measured device-to-device memcpy: "
             f"{f'{memcpy:.1f} GB/s' if memcpy else 'no memcpy_d2d rows'}"
             + (f"; T4 datasheet {T4_SPEC_GBPS} GB/s (spec only)." if "T4" in gpu else "."),
             "", f"Rows with fewer than PASSES={passes} passes are flagged.", ""]
    for k in ("q2a", "q2b", "q3"):
        if k not in frames:
            continue
        df, base = frames[k]
        header, rows = kernel_summary_rows(k, df, base, memcpy, passes)
        parts += [f"## {k.upper()}", "", _md_table(header, rows), ""]
    if status:
        parts += ["## Status", "", _md_table(["kernel", "verified"],
                                             [[k, "yes" if v else "NO"] for k, v in status.items()]), ""]
    p = out / "summary.md"
    p.write_text("\n".join(parts), encoding="utf-8")
    return p


def load_dir(directory, out, *, status):
    """Render a fresh directory report using the caller's verification records."""
    directory = Path(directory)
    # These are the names directory mode can generate. Clear them before
    # rendering so a failed run cannot leave figures from an earlier run.
    for k in KERNELS:
        for suffix in ("time_vs_d", "ns_per_elem_vs_d", "stages_vs_d", "not_plotted"):
            (out / f"{k}_{suffix}.png").unlink(missing_ok=True)
    for name in ("gbps_vs_d.png", "summary.md"):
        (out / name).unlink(missing_ok=True)

    verified = {k: status.get(k) is True for k in KERNELS}
    baselines = None
    bpath = directory / "baselines.csv"
    if bpath.exists():
        baselines, _ = load_csv(bpath)
    paths, frames, gpu = [], {}, ""
    for k in KERNELS:
        csv = directory / f"{k}.csv"
        if not verified[k]:
            reason = "verified=0 in STATUS.csv" if status.get(k) is False else "no valid verification row"
            p = out / f"{k}_not_plotted.png"
            make_placeholder(k, reason, p)
            paths.append(p)
            continue
        if not csv.exists():
            p = out / f"{k}_not_plotted.png"
            make_placeholder(k, f"{csv.name} missing", p)
            paths.append(p)
            continue
        base = None
        if baselines is not None and k in BASELINE_NAME and "baseline" in baselines.columns:
            base = baselines[baselines["baseline"] == BASELINE_NAME[k]]
        paths += plot_csv(csv, out, baseline=base, kernel=k)
        if k in GBPS_SPEC:
            df, note = load_csv(csv)
            if "correct" in df.columns:
                df = df[df["correct"] != 0]   # already warned by plot_csv
            frames[k] = (add_gbps(df, k), baseline_gbps(base, k))
            gpu = gpu or note
    memcpy = memcpy_plateau_gbps(baselines)
    if frames:
        p = out / "gbps_vs_d.png"
        make_gbps_figure(frames, memcpy, gpu, p)
        paths.append(p)
    paths.append(write_summary(directory, out, verified, frames, memcpy, gpu))
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("path", nargs="?", default="results/q2a_sweep_t4_warm.csv",
                    help="a CSV, or a results directory")
    ap.add_argument("--out", default=None, help="output directory (default: next to the input)")
    a = ap.parse_args(argv)

    src = Path(a.path)
    if src.is_dir():
        out = Path(a.out) if a.out else src
        out.mkdir(parents=True, exist_ok=True)
        paths = load_dir(src, out, status=read_status(src))
    else:
        out = Path(a.out) if a.out else src.parent
        out.mkdir(parents=True, exist_ok=True)
        paths = plot_csv(src, out)
    for p in paths:
        print(p)
    return paths


if __name__ == "__main__":
    main()
