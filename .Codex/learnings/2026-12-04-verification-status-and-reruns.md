# Verification status and report reruns

Date 2026-12-04 · Scope project · Applies when a benchmark report is regenerated in an existing output directory.

## Context

- The timing CSV and `STATUS.csv` are separate outputs. A timing CSV alone carries no verification verdict.
- Directory mode writes kernel figures, placeholders, a shared bandwidth figure, and a summary into the same output directory on successive runs.

## Approach

1. Validate the status file at the CLI boundary and inject the resulting mapping into the directory renderer.
2. Before rendering, clear the filenames owned by directory mode so the next run produces one current set of figures and placeholders.
3. Use a single status snapshot for figure eligibility and the summary.

## Decision rules

- If a kernel lacks a unique valid row with `verified=1`, give it a placeholder and omit its timing results.
- If an output directory is reused, check both transitions between verified and unverified. Include aggregate figures because they may still contain the old kernel.
- If a file is outside the directory renderer's output names, preserve it.

## Verification

- Run `python -m pytest -q -p no:cacheprovider` to exercise malformed status, missing status with a timing CSV present, and repeated rendering with injected status.
- The rerun test checks the actual directory after each run, including old figure and placeholder removal, the summary, and preservation of an unrelated file.
