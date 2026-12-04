"""plot.py against hand-made fixtures (no GPU). Run: python -I -m pytest tests/test_plot_fixtures.py -q

Covers: kind detection, pass ordering (unix_ms vs row order), every figure kind is
written, the legacy single-CSV call, the verified-only filter, correct=0 rows,
a missing kernel CSV, and the 513 annotation appearing only when 512 and 513 exist.
"""
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

import plot

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "tests" / "fixtures"
Q2A = ROOT / "results" / "q2a_sweep_t4_warm.csv"


def read(name):
    return pd.read_csv(FIX / name, comment="#")


# ---- unit: detect_kind, add_pass_index, drop_incorrect ----

def test_detect_kind_by_columns():
    assert plot.detect_kind(read("q3_fixture.csv")) == "q3"
    assert plot.detect_kind(read("q2b_fixture.csv")) == "batch"
    assert plot.detect_kind(pd.read_csv(Q2A, comment="#")) == "batch"
    q1 = read("q1_fixture.csv")
    assert "unix_ms" not in q1.columns
    assert plot.detect_kind(q1) == "q1"


def test_q2b_passes_ordered_by_unix_ms_not_row_order():
    df = plot.add_pass_index(read("q2b_fixture.csv"), ["N", "d"])
    # Row 0 (unix_ms 1000) is the second pass in time: rows with 900/901 came first.
    assert df.loc[0, "pass"] == 1
    assert df.loc[3, "unix_ms"] == 901 and df.loc[3, "pass"] == 0
    assert sorted(df[df["d"] == 8]["pass"]) == [0, 1, 2]


def test_q1_passes_follow_row_order():
    df = plot.add_pass_index(read("q1_fixture.csv"), ["d"])
    assert list(df["pass"]) == [0, 0, 1, 1]


def test_incorrect_q3_rows_dropped_with_warning(capsys):
    df = plot.drop_incorrect(read("q3_fixture.csv"), "q3")
    assert (df["correct"] == 1).all()
    assert 4096 not in set(df["d"])
    assert "correct=0" in capsys.readouterr().out


def test_drop_incorrect_without_column_is_noop():
    df = read("q2b_fixture.csv").drop(columns="correct")
    assert len(plot.drop_incorrect(df, "x")) == len(df)


# ---- integration: CSV and directory modes ----

def test_legacy_single_csv_call_writes_two_q2a_pngs(tmp_path):
    paths = plot.main([str(Q2A), "--out", str(tmp_path)])
    names = sorted(p.name for p in paths)
    assert names == ["q2a_sweep_t4_warm_ns_per_elem_vs_d.png",
                     "q2a_sweep_t4_warm_time_vs_d.png"]
    assert all(p.stat().st_size > 0 for p in paths)


@pytest.mark.parametrize("name,expected", [
    ("q1_fixture.csv", ["q1_fixture_time_vs_d.png"]),
    ("q2b_fixture.csv", ["q2b_fixture_ns_per_elem_vs_d.png", "q2b_fixture_time_vs_d.png"]),
    ("q3_fixture.csv", ["q3_fixture_stages_vs_d.png"]),
])
def test_each_kind_writes_its_png(tmp_path, name, expected):
    paths = plot.main([str(FIX / name), "--out", str(tmp_path)])
    assert sorted(p.name for p in paths) == expected
    assert all(p.exists() for p in paths)


def test_directory_mode_plots_every_verified_kernel(tmp_path):
    names = {p.name for p in plot.main([str(FIX / "full"), "--out", str(tmp_path)])}
    assert {"q1_time_vs_d.png", "q2a_time_vs_d.png", "q2b_time_vs_d.png",
            "q3_stages_vs_d.png"} <= names
    assert not any("not_plotted" in n for n in names)


def test_verified_zero_gives_placeholder_even_with_csv(tmp_path, capsys):
    names = {p.name for p in plot.main([str(FIX / "q3_unverified"), "--out", str(tmp_path)])}
    assert "q3_not_plotted.png" in names
    assert "q3_stages_vs_d.png" not in names
    assert "verified=0" in capsys.readouterr().out


@pytest.mark.parametrize("contents", [
    "",
    "kernel,swept\nq3,1\n",
    "kernel,verified,verified\nq3,1,1\n",
    "kernel,verified\nq3\n",
    'kernel,verified\nq3,"1\n',
])
def test_invalid_status_file_verifies_no_kernels(tmp_path, contents):
    (tmp_path / "STATUS.csv").write_text(contents, encoding="utf-8")
    assert plot.read_status(tmp_path) == {}


def test_duplicate_and_invalid_status_rows_cannot_verify_a_kernel(tmp_path):
    (tmp_path / "STATUS.csv").write_text(
        "kernel,verified\nq1,1\nq2a,1.0\nq2b,2\nq3,1\nq3,1\n",
        encoding="utf-8",
    )
    assert plot.read_status(tmp_path) == {"q1": True}


def test_missing_status_skips_existing_timing_csv(tmp_path):
    shutil.copyfile(FIX / "q3_fixture.csv", tmp_path / "q3.csv")
    names = {p.name for p in plot.main([str(tmp_path)])}
    assert names == {*(f"{k}_not_plotted.png" for k in plot.KERNELS), "summary.md"}
    assert "| q3 | NO |" in (tmp_path / "summary.md").read_text(encoding="utf-8")


def test_rerun_replaces_stale_figures_using_injected_status(tmp_path):
    source = tmp_path / "results"
    source.mkdir()
    shutil.copyfile(FIX / "q3_fixture.csv", source / "q3.csv")
    out = tmp_path / "figures"
    out.mkdir()
    unrelated = out / "notes.txt"
    unrelated.write_text("keep this", encoding="utf-8")

    plot.load_dir(source, out, status={"q3": True})
    assert (out / "q3_stages_vs_d.png").is_file()
    assert (out / "gbps_vs_d.png").is_file()

    plot.load_dir(source, out, status={"q3": False})
    assert (out / "q3_not_plotted.png").is_file()
    assert not (out / "q3_stages_vs_d.png").exists()
    assert not (out / "gbps_vs_d.png").exists()
    assert "## Q3" not in (out / "summary.md").read_text(encoding="utf-8")

    plot.load_dir(source, out, status={"q3": True})
    assert (out / "q3_stages_vs_d.png").is_file()
    assert not (out / "q3_not_plotted.png").exists()
    assert unrelated.read_text(encoding="utf-8") == "keep this"


def test_missing_kernel_csv_gives_placeholder_not_crash(tmp_path):
    d = tmp_path / "in"
    shutil.copytree(FIX / "full", d)
    (d / "q2b.csv").unlink()
    names = {p.name for p in plot.main([str(d), "--out", str(tmp_path / "out")])}
    assert "q2b_not_plotted.png" in names


# ---- figure contents: Q3 curves, baselines, 513 annotation ----

@pytest.fixture
def captured_axes(monkeypatch):
    """Keeps every Axes plot.py draws, instead of closing the figure."""
    axes = []
    real = plt.close
    monkeypatch.setattr(plot.plt, "close", lambda fig=None: axes.extend(fig.axes) if fig else real())
    yield axes
    real("all")


def labels(ax):
    return [l.get_label() for l in ax.get_lines()]


def test_q3_figure_has_four_stages_and_dashed_naive(tmp_path, captured_axes):
    base = read("full/baselines.csv")
    plot.make_q3_plot(read("q3_fixture.csv"), "t", tmp_path / "q3.png",
                      baseline=base[base["baseline"] == "thrust_merge"])
    ls = labels(captured_axes[0])
    for stage in ("partition", "merge (mergeLarge_k)", "total", "naive"):
        assert any(stage in l for l in ls), stage
    naive = next(l for l in captured_axes[0].get_lines() if "naive" in l.get_label())
    assert naive.get_linestyle() == "--"
    assert "thrust::merge (library baseline)" in ls


def test_q2b_baseline_only_at_matching_N(tmp_path, captured_axes, capsys):
    base = read("full/baselines.csv")
    seg = base[base["baseline"] == "cub_segsort"].assign(N=5)   # wrong N on purpose
    plot.make_plot(read("q2b_fixture.csv"), "median_ms", "ms", "t", tmp_path / "a.png",
                   log_y=True, baseline=seg)
    assert not any("library baseline" in l for l in labels(captured_axes[0]))
    assert "no baseline row with N" in capsys.readouterr().out


def test_513_annotation_only_when_both_d_present(tmp_path, captured_axes):
    q2a = pd.read_csv(Q2A, comment="#")
    plot.make_plot(q2a, "median_ms", "ms", "t", tmp_path / "a.png", log_y=True)
    plot.make_plot(q2a[q2a["d"] != 512], "median_ms", "ms", "t", tmp_path / "b.png", log_y=True)
    with_both, without = captured_axes
    assert any("513" in t.get_text() for t in with_both.texts)
    assert not any("513" in t.get_text() for t in without.texts)


# ---- 05-02 Task 2: GB/s, memcpy reference, summary.md, wrapper ----

def test_gbps_uses_8_bytes_per_element():
    # 1e6 elements in 1 ms -> 8e6 B / 1e-3 s = 8 GB/s
    assert plot.gbps(1_000_000, 1.0) == pytest.approx(8.0)


def test_memcpy_plateau_is_largest_buffer_read_plus_write():
    base = pd.DataFrame({"baseline": ["memcpy_d2d"] * 3 + ["thrust_merge"],
                         "d": [1_000_000, 4_000_000, 4_000_000, 9_000_000],
                         "median_ms": [1.0, 0.040, 0.050, 0.001]})
    # largest memcpy buffer 4e6 B, median 0.045 ms -> 2 * 4e6 / 0.045e6 = 177.8 GB/s
    assert plot.memcpy_plateau_gbps(base) == pytest.approx(2 * 4e6 / 0.045e6)
    assert plot.memcpy_plateau_gbps(base[base["baseline"] != "memcpy_d2d"]) is None


def test_directory_mode_writes_gbps_figure_and_summary(tmp_path):
    names = {p.name for p in plot.main([str(FIX / "full"), "--out", str(tmp_path)])}
    assert {"gbps_vs_d.png", "summary.md"} <= names
    md = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "memcpy" in md and "8 B x elements" in md
    assert "speedup vs naive" in md and "speedup vs library" in md
    assert "| 10000 | 512 | 0.5038 | 0.0984 | 81.3 |" in md   # Q2a row, checked by hand
    assert "FEWER THAN 3" in md                               # fixture has 2 Q2a passes
    assert "4096" not in md                                   # correct=0 Q3 row excluded


def test_unverified_kernel_absent_from_summary_tables(tmp_path):
    plot.main([str(FIX / "q3_unverified"), "--out", str(tmp_path)])
    md = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "## Q3" not in md
    assert "| q3 | NO |" in md


def test_passes_threshold_read_from_session(tmp_path):
    d = tmp_path / "in"
    shutil.copytree(FIX / "full", d)
    (d / "session.txt").write_text("PASSES=2\n", encoding="utf-8")
    plot.main([str(d), "--out", str(tmp_path / "out")])
    assert "FEWER THAN" not in (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")


def test_scripts_wrapper_runs(tmp_path):
    import subprocess, sys
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "plot.py"), str(FIX / "full"),
                        "--out", str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "summary.md").exists()
