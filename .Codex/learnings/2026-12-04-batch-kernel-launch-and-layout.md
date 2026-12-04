# CUDA batch launch geometry and per-item metadata

Date 2026-12-04 · Scope project · Applies when a kernel groups threads by fixed output size and strides across independent inputs.

## Context

- Q2a packs pairs in fixed-size slots of length `d`. Each pair can have a different A/B boundary.
- The CPU driver chooses launch geometry. The device sees the geometry it actually received.

## Approach

1. Derive pairs per block from `blockDim.x / d` inside the kernel. Use that count for both the initial pair index and grid stride.
2. Carry one split per pair. Derive the flat offset from the current pair index and use that same index to read the split.
3. Keep metadata transfers outside timing, and preserve the CSV schema for uniform-split sweeps.

## Decision rules

- If the GPU accepts more than one legal launch geometry, compare outputs with the CPU oracle using a smaller block and a grid that forces repeated strides.
- If per-item metadata can vary, put multiple values in one launch and check every output slot. Separate uniform launches can pass even when the kernel uses one split for all pairs.
- If `nvcc` and a CUDA device are unavailable, host emulation can check the kernel body and driver data flow. Record device compilation and execution as pending.

## Verification

- The standalone CPU grid test and full host-emulated driver each passed 315 cases. Quick driver verification passed 210 cases.
- The host-emulated sweep produced all 14 rows in reverse order with the existing schema. Timing was stubbed.
