# Q2a needs a separate A length for each pair

**Status as of 4 December 2026:** The helper, kernel, and driver now carry per-pair A lengths. The CPU suite and host-emulated driver passed. CUDA compilation and device verification are pending.

## Reproduction and cause

With total size `d = 4`, pack these two pairs into the same flat buffer.

| Pair | A | B | Expected merge |
|---|---|---|---|
| 0 | `[4]` | `[1, 2, 3]` | `[1, 2, 3, 4]` |
| 1 | `[2, 5, 7]` | `[1]` | `[1, 2, 5, 7]` |

The start of pair `i` is always at offset `i * d`. A single batch-wide `nA = 1` makes the original helper read pair 1 as `A=[2], B=[5, 7, 1]`. The search assumes sorted inputs, so it returns 2 where the expected first value is 1. The course brief fixes the total length `d` for all pairs. Course brief, p. 8 (local source: `Proj2026.pdf`) · [Original reproduction and project review](../REVIEW.md)

## Change and verification

`merge_batch_element` now takes a read-only array pointer, `const size_t* nA`. For pair `i`, it reads `lenA = nA[i]`, starts B at `A + lenA`, and passes `nB = d - lenA` to `merge_path_element`. The kernel's current grid-stride pair index `gbx` is the helper's `i`. Each iteration uses the split for the pair it processes. [Merge helper](../common/batch_merge.cuh#L20) · [Kernel loop](../src/q2a_merge_small_batch.cu#L45)

The updated C++17 CPU suite passed **315/315 cases** with MSVC, including **63 mixed-split cases**. Each case checks every output against `std::merge` and verifies that every output slot is written exactly once. An earlier scratch test forced the helper to read `nA[0]` for every pair and failed **35 cases** out of the then-current 200. [CPU tests](../tests/test_batch_cpu.cpp#L68)

The verification and sweep paths copy N lengths to device memory and pass the pointer to `mergeSmallBatch_k`. The verification inputs include empty A and empty B within the same batch. The sweep retains uniform splits and its existing CSV format, with transfers outside the timed interval. The host-emulated driver passed full and quick verification and produced all 14 expected sweep rows using a stub timer. [CUDA verification driver](../src/q2a_merge_small_batch.cu#L92) · [Sweep](../src/q2a_merge_small_batch.cu#L173)
