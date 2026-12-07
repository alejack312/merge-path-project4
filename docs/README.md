# Project 4: Merge Big and Batch Sort Small (GPU Merge Path in CUDA)

Sorbonne Université — M2 HPCA (*Calcul haute performance : programmation et algorithmique avancées*)

## Repository Structure

| File | Description |
| :--- | :--- |
| `common.cuh` | Shared `testCUDA` error macro, GPU hardware query, rectangular-clamped `mergePathDiagonal` device function, portable `cudaMemPrefetchAsync`, and wall-clock timer helpers. |
| `timer.h` | Course CPU timer utility by Lokman A. Abbas-Turki. |
| `part1_merge_small.cu` | **Part 1:** Single-block `mergeSmall_k` ($|A| + |B| \le 1024$) using coalesced shared-memory loading, register-resident binary search, and 11 verification cases (`int` & `float`). |
| `part2_batch_merge_sort.cu` | **Part 2a & 2b:** Multi-pair-per-block `mergeSmallBatch_k` (`Qt`/`tidx`/`gbx`), single-kernel on-chip ping-pong `sortSmallBatch_k` (arbitrary $d \le 1024$), and end-to-end host-to-GPU pipeline comparison (Pageable, Pinned `cudaHostAlloc`, 4-Stream Breadth-First Async, Unified Memory + Prefetch, Mapped Zero-Copy). |
| `part3_merge_big.cu` | **Part 3:** Multi-block large merge comparing `mergeBigNaive_k`, Two-Stage GPU Merge Path (`partitionBig_k` + sliding-window `mergeBig_k<T, 256, 5>`), `thrust::merge`, CPU `std::merge`, block-count tuning, and VRAM vs. Pageable/Pinned/Mapped memory placement. |
| `Makefile` | Builds `part1`, `part2`, and `part3` with `nvcc -O3`. |

## Build & Run

Default target architecture is NVIDIA L4 (`sm_89`). Override `ARCH` for other GPUs (e.g., `sm_75` for T4, `sm_80` for A100):

```bash
make                # Build all three executables (default ARCH=sm_89)
make ARCH=sm_75     # Build for NVIDIA T4
make run            # Execute Parts 1, 2, and 3 sequentially (generates CSV logs)
make clean          # Remove binaries and generated CSVs
