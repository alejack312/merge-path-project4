"""Summarise scripts/run_bisect.sh. Usage: python3 scripts/analyze_bisect.py OUT_DIR

Prints Q2a merge ms per d for ./part2 (first and last) and for check_and_time --method b2b at
warm-up 0, 300 and 3000 ms (two rounds of 0 and 3000), the ratios to the first ./part2 run, and
SM clock, power and temperature per phase. It reports numbers only.
"""
import sys
from pathlib import Path

import pandas as pd

out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/bisect")
pd.set_option("display.width", 220)


def part2(path):
    t = Path(path).read_text(errors="replace")
    blk = t.split("MODE: fixed_N_50k | TYPE: int", 1)[1].split("PART 2b END-TO-END", 1)[0]
    r = {}
    for line in blk.splitlines():
        c = [x.strip() for x in line.split("|")]
        if len(c) == 11 and c[0].isdigit():
            r[int(c[0])] = float(c[4])
    return r


cols = {"part2_first": part2(out / "part2_first.log"), "part2_last": part2(out / "part2_last.log")}
for f in sorted(out.glob("q2a_w*_r*.csv")):
    df = pd.read_csv(f, comment="#")
    assert (df["correct"] == 1).all(), f.name
    cols[f.stem.replace("q2a_", "")] = df.groupby("d")["median_ms"].mean().to_dict()  # b2b mean per launch, ms
t = pd.DataFrame(cols).dropna(subset=["part2_first"]).sort_index()
order = ["part2_first", "w0_r1", "w0_r2", "w300_r1", "w3000_r1", "w3000_r2", "part2_last"]
t = t[[c for c in order if c in t.columns]]
print("=== Q2a merge, ms per launch (N = 50,000, int)")
print(t.round(4).to_string())
print("\n=== ratio to part2_first")
print(t.div(t["part2_first"], axis=0).round(2).to_string())

clk = pd.read_csv(out / "clocks.csv", skipinitialspace=True)
clk.columns = [c.strip() for c in clk.columns]
clk["t"] = (pd.to_datetime(clk["timestamp"], format="%Y/%m/%d %H:%M:%S.%f") - pd.Timestamp("1970-01-01")) // pd.Timedelta("1ms")
num = lambda s: pd.to_numeric(s.astype(str).str.replace(r"[^0-9.]", "", regex=True), errors="coerce")
clk["sm"], clk["w"], clk["c"] = num(clk["clocks.current.sm [MHz]"]), num(clk["power.draw [W]"]), num(clk["temperature.gpu"])
ph = pd.read_csv(out / "phases.txt", header=None, names=["name", "ms"]).set_index("name")["ms"]
rows = []
for name in [n[:-6] for n in ph.index if n.endswith("_start")]:
    s = clk[(clk.t >= ph[name + "_start"]) & (clk.t < ph[name + "_end"])]
    if len(s):
        rows.append((name, round((ph[name + "_end"] - ph[name + "_start"]) / 1000), s.sm.median(), s.sm.min(), s.sm.max(), s.w.median(), s.c.max()))
print("\n=== GPU state per phase")
print(pd.DataFrame(rows, columns=["phase", "sec", "sm_med", "sm_min", "sm_max", "W_med", "tempC_max"]).to_string(index=False))
