# Merge Big and Batch Sort Small (HPCA Project 4)

CUDA implementations of GPU Merge Path (Green, McColl & Bader, ICS 2012).
Team: Koshik Seeburrun, Alejandro Jackson. Sorbonne Universite, UM5IN952.

## Environment

Recorded from the GPU host session on 2026-12-02 (raw output in `.planning/phases/01-environment-code-inventory/host-session.log`).

- GPU name: Tesla T4
- Compute capability (SM): 7.5 (`SM=75`)
- Driver version: 580.82.07
- `nvcc --version` release line: Cuda compilation tools, release 13.0, V13.0.88
- Host used: Google Colab, T4 GPU runtime
- Date: 2026-12-02
- Build line: `make SM=75 probe`
- Build line without make: `nvcc -O3 -std=c++17 -lineinfo -arch=sm_75 -Icommon src/probe.cu -o probe`

## Build

Find the SM value with `nvidia-smi --query-gpu=name,compute_cap --format=csv`
(compute capability 7.5 becomes `SM=75`). The Makefile refuses to build
without `SM`. Run `./probe`; it must print the GPU line and `PASS`.

Never paste credentials, tokens or host passwords into this file or into
any output you commit.

## Q3: merging two large arrays across many blocks

Build and check:

```bash
make -f Makefile -f q3.mk SM=75 q3
./q3 --verify                  # size, split and key matrix, then the largest d, against std::merge
make -f Makefile -f q3.mk SM=75 q3_sanitize
./q3 --sweep --csv results/q3_sweep.csv
./q3 --sweep --reverse --csv results/q3_sweep.csv
```

### How the two stages work

A single block cannot merge arrays of hundreds of millions of elements, so
the merge is cut into tiles of `Q3_TILE = 1024` outputs and each tile goes to
its own block. The work happens in two kernels that share one array,
`aSplit[]`, whose contract lives in `common/q3_split.cuh`.

The partition stage, `partition_k`, runs one diagonal search per tile
boundary. Entry `b` of `aSplit[]` is the number of elements of A that come
before output `b * 1024` in the merged result, and the matching position in B
follows from the diagonal. This is the only place where the search touches
global memory, and it runs once per tile rather than once per output.

The merge stage, `mergeLarge_k` (`src/q3_merge_tile.cuh`), gives each block
one tile. Merge Path guarantees that a tile of 1024 outputs is built from a
slice of A and a slice of B whose lengths sum to exactly 1024, although the
proportion between the two is unknown in advance. The block therefore loads
both slices, A first and then B, into a single shared buffer of 1024 ints
with coalesced reads. After one barrier, every thread runs its own diagonal
search inside that buffer and writes one output. The scattered reads of the
binary search hit shared memory, and global memory is read once and written
once per element, in contiguous runs.

### Results

Measured on a Tesla T4 (sm_75, driver 580.82.07, CUDA 13.0) in Colab on
2026-12-07, at commit `695c996`. For each d we ran 3 s of back-to-back
launches to bring the GPU to a sustained clock, then took the median of 20
launches. The sweep ran forward and then in reverse, and both passes are in
`results/q3_sweep_t4_warm.csv`. Every row matched `std::merge` exactly
(`correct=1`).

The timed kernel is `mergeLarge_k` alone, with `aSplit[]` computed on the
host. The partition kernel and the naive one-search-per-output kernel are not
yet integrated, so the `partition_ms`, `total_ms` and `naive_ms` columns are
empty, and the partition share of the total and the speed-up over the naive
merge are still to be measured.

Above about one million elements the merge time grows linearly with d. The
cost per element sits between 0.080 and 0.085 ns from d = 2^20 (0.089 ms) to
d = 2^28 (21.59 ms), and each doubling of d from 2^24 upward multiplies the
time by 1.98 to 2.00. Below that size the fixed cost of the launch weighs
more: at d = 2^16 the kernel takes 0.0087 ms, which is 0.133 ns per element,
because 64 blocks are not enough to fill the 40 multiprocessors of the T4 for
long. The forward and reverse passes agree within 0.5% for every d from 2^24
upward, and within 6% between 2^19 and 2^23, the largest gap being 5.9% at
2^19. The memory clock stayed at
5000 MHz for the whole run.

At d = 2^28 the kernel reads and writes 4 bytes per element, which comes to
about 99 GB/s, roughly a third of the 320 GB/s the T4 is specified for.
*Unverified:* that comparison uses the data-sheet figure, not a measured copy
on this GPU, and whether the merge is bound by memory bandwidth will be
settled when Phase 5 times `cudaMemcpy` on the same host.

The largest d in the sweep is 2^28 = 268,435,456 elements. Device memory did
not set that limit, since 14,807 MiB were free and would hold about 1.29
billion elements of A, B and the output. We capped d at 2^28 so that every
row could be compared in full against `std::merge` in host memory.
