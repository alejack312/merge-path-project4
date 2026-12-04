# Q2a skips valid pairs with smaller CUDA blocks

**Status as of 4 December 2026:** The kernel now derives its pair count from the launched block size. The CPU suite and host-emulated driver passed. CUDA compilation and device verification are pending.

## Reproduction and cause

Launch Q2a with 1,000 pairs, `d = 4`, 1,000 blocks, and four threads per block. Each block has exactly one group of four threads and should merge one pair. The original kernel used `1024 / d` to calculate its initial pair index and grid stride, so each block behaved as though it had 256 groups. Blocks 0–3 processed pairs 0, 256, 512, and 768. The remaining blocks started beyond the end of the batch. This left 3,984 of 4,000 output slots unwritten. The original test used maximal packing, which hid the bug. [Kernel indexing](../src/q2a_merge_small_batch.cu#L41) · Course brief, p. 8 (local source: `Proj2026.pdf`)

## Host and kernel calculations

An earlier edit used `blockDim.x / d` directly in the shared helper and broke CPU compilation with MSVC error C2065. CUDA provides `blockDim.x` to device code once the kernel launches. The CPU driver uses `1024 / d` for its maximal-packing launch policy. [Shared helper](../common/batch_merge.cuh#L41) · [Sweep launch calculation](../src/q2a_merge_small_batch.cu#L181)

The kernel computes `const size_t ppb = blockDim.x / d;` and uses it for both the initial pair index and its stride. The verification driver includes maximal packing, one pair per block, and a seven-block grid that forces repeated strides. Every output is compared with `std::merge`. [Verification launch matrix](../src/q2a_merge_small_batch.cu#L130)

## Option using a CUDA compilation macro

CUDA defines `__CUDA_ARCH__` during device compilation and leaves it undefined during host compilation. A preprocessor conditional lets the shared helper reference `blockDim.x` only in its device version. [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#cuda-arch)

```cpp
MP_HD size_t batch_ppb(size_t d)
{
#if defined(__CUDA_ARCH__)
    return blockDim.x / d;
#else
    return 1024 / d;
#endif
}
```

With this option, the host helper returns the maximum number of pairs that fit in a block, while the device helper returns the number of pairs assigned by the actual launch. The kernel-local calculation keeps that distinction explicit. A CPU test of the indexing should supply the simulated block size explicitly so it can exercise smaller blocks. The macro variant is documented here as an option and has not been built with CUDA in this review.

## Verification

I compiled a temporary host harness that executes each thread of the actual kernel body serially. The baseline uses the original helper. The proposed version restores that helper and changes the kernel's calculation to `blockDim.x / d`. All launches used 1,000 pairs with a fixed A/B split. The table counts unwritten output slots.

| d | Threads per block | Blocks | Original | Proposed |
|---:|---:|---:|---:|---:|
| 4 | 4 | 1,000 | 3,984 | 0 |
| 4 | 4 | 7 | 3,984 | 0 |
| 3 | 96 | 7 | 2,712 | 0 |
| 4 | 1,024 | 4 | 0 | 0 |

Every proposed output also matched its expected value. The updated CPU grid suite passed **315/315** and now checks both block sizes. The full driver with the actual kernel body executed serially passed **315/315** in full verification and **210/210** in quick verification, including mixed splits at `d=4` with both 1,001 and seven four-thread blocks. These were CPU runs. See the [mixed-splits report](q2a-mixed-splits.md) for the other Q2a issue.
