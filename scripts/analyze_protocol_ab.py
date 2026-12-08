"""Summarise the same-session protocol A/B written by scripts/run_protocol_ab.sh.

Usage:  python scripts/analyze_protocol_ab.py results/protocol_ab

Prints, per question and d, the single-launch median, the back-to-back mean measured on
the same buffers in the same session, and their ratio (single / b2b). For q2a and q2b it
also prints the standalone part2 number from the same session (N = 50,000, int). It makes
no claim about cause: it reports ratios, clocks and register counts.
"""

import sys
from pathlib import Path

import pandas as pd

out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/protocol_ab")
pd.set_option("display.width", 200)


def load(q):
    df = pd.read_csv(out / f"ab_{q}.csv", comment="#")
    assert (df["correct"] == 1).all(), f"{q}: unverified row"
    single = df[df["question"] == q].groupby("d")["median_ms"].agg(single_fwd_rev_mean="mean", single_min="min", single_max="max")
    b2b = df[df["question"] == f"{q}_b2b"].groupby("d")["median_ms"].agg(b2b_mean="mean", b2b_min="min", b2b_max="max")
    t = single.join(b2b)
    t["single/b2b"] = t["single_fwd_rev_mean"] / t["b2b_mean"]
    return t


def standalone_part2():
    path = out / "part2_standalone.log"
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8", errors="replace")
    if "MODE: fixed_N_50k | TYPE: int" not in text:
        return {}
    block = text.split("MODE: fixed_N_50k | TYPE: int", 1)[1].split("PART 2b END-TO-END", 1)[0]
    rows = {}
    for line in block.splitlines():
        c = [x.strip() for x in line.split("|")]
        if len(c) == 11 and c[0].isdigit():
            rows[int(c[0])] = {"q2a": float(c[4]), "q2b": float(c[7])}
    return rows


part2 = standalone_part2()
for q in ("q1", "q2a", "q2b"):
    if not (out / f"ab_{q}.csv").exists():
        print(f"\n{q}: no file")
        continue
    t = load(q)
    if part2 and q in ("q2a", "q2b"):
        t["part2_standalone"] = [part2.get(d, {}).get(q) for d in t.index]
        t["single/part2"] = t["single_fwd_rev_mean"] / t["part2_standalone"]
        t["b2b/part2"] = t["b2b_mean"] / t["part2_standalone"]
    print(f"\n=== {q}: ms (N = 50,000 for q2a and q2b; q1 is one block)")
    print(t.round(4).to_string())
    if q != "q1":
        small, large = t[t.index <= 128], t[t.index >= 256]
        print(f"mean single/b2b  d<=128: {small['single/b2b'].mean():.3f}   d>=256: {large['single/b2b'].mean():.3f}")

res = out / "resource_usage.txt"
if res.exists():
    print("\n=== registers and shared memory per kernel (standalone part2 vs check_and_time)")
    print(res.read_text())

clk = out / "clocks.csv"
if clk.exists():
    c = pd.read_csv(clk, skipinitialspace=True)
    c.columns = [x.strip() for x in c.columns]
    for col in ("clocks.current.sm [MHz]", "clocks.current.memory [MHz]", "power.draw [W]", "temperature.gpu"):
        if col in c.columns:
            v = pd.to_numeric(c[col].astype(str).str.replace(r"[^\d.]", "", regex=True), errors="coerce")
            print(f"{col:32s} min {v.min():8.1f}  median {v.median():8.1f}  max {v.max():8.1f}")
    if "clocks_throttle_reasons.active" in c.columns:
        print("throttle reasons seen:", sorted(c["clocks_throttle_reasons.active"].astype(str).unique()))
