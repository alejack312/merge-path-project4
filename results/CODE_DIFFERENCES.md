# How Koshik's code differs from ours

This note compares Koshik's implementation (`src/`, formerly `Project 4/Codes/`, now the single codebase on branch `unified-koshik`) with our earlier one (`src/` on branch `q3-merge-kernel`). It covers what each kernel does differently, what we think explains his speedups, and what his own test harness did not check. The timings it refers to are in `results/COMPARISON_T4.md` and `results/unified/`.

Where a statement explains a speedup, it is our reading of the code. We have not profiled either kernel, so those explanations are unverified.

## Q3: one large merge

Both versions split the work in two stages. A partition stage finds where each block starts on its diagonal, and a merge stage merges each block's slice. The merge stages differ a lot.

| | Ours (`mergeLarge_k`) | His (`mergeBig_k<T, 256, 5>`) |
|---|---|---|
| Blocks | One block per tile of 1024 outputs, so d / 1024 blocks (about 262,000 at 2^28) | P = 4 x SM count blocks (160 on the T4), each owning a contiguous chunk of about d / P outputs |
| Threads per block | 1024 | 256 |
| Outputs per thread | 1 | 5 per window, over many windows |
| Work inside a block | Load the tile into shared memory once, then every thread runs a binary search for its one output | Loop over the chunk in sliding windows of 1280 elements. Each window loads A and B into shared memory, each thread runs one binary search, then merges 5 elements sequentially, the block writes the 1280 results, and the window slides by what was consumed |
| Searches per output | 1 (log2 1024 = 10 probes) | 1 per 5 outputs |
| Index type | `size_t` (works past 2^31 elements) | `int` (limited to under 2^31 total elements) |
| Partition stage | A host stand-in, never moved to the GPU | `partitionBig_k` on the GPU, included in his time |

### What we think is behind his 1.9x

1. **Five times fewer binary searches.** Each of his threads searches once and then does 5 cheap sequential merge steps. Ours searches for every output. The merge itself is memory bound, so this alone would not explain 1.9x, but it removes most of the shared-memory traffic and instruction count.
2. **Far fewer blocks.** He launches 160 long-lived blocks that stream through their chunk. We launch about 262,000 short blocks, and each pays for scheduling, a fresh global load, a `__syncthreads()`, and a tail where some threads idle.
3. **Bank-conflict-free writes.** He stages the 5 outputs per thread in shared memory (`sM`) and then writes them to global memory with contiguous, coalesced stores. Because 5 is odd, the strided shared-memory writes hit 32 different banks. Our threads write straight to global memory, which is coalesced too, so this point matters less.

The result is that his kernel reaches about 185 GB/s on the T4, against our 99 GB/s. The T4's peak is 320 GB/s.

## Q2a: many small merges

| | Ours | His (`mergeSmallBatch_k`) |
|---|---|---|
| Algorithm | One thread per output, a binary search in shared memory | The same |
| Block size | 1024 threads | `chooseBatchBlockSize`: 512 for d up to 512, otherwise the largest multiple of d that fits in 1024 |
| Speedup on the T4 | | about 2x for d up to 256, about 1.3x at d = 1024 |

The algorithm is the same, so the speedup must come from how the work is packed into blocks. The T4 runs at most 1024 threads per SM. With 512-thread blocks, two blocks share an SM, so one block can compute while the other waits at `__syncthreads()`. With our 1024-thread blocks, the SM idles at every barrier. This explanation is unverified.

## Q1 and Q2b

We never wrote our own Q1 or Q2b kernels, so there is nothing to compare. His Q1 (`mergeSmall_k`) is one block that merges in shared memory. His Q2b (`sortSmallBatch_k`) is a bottom-up merge sort inside one block per array, ping-ponging between two shared-memory buffers.

## What his verification did not check

Every one of his test programs compares the GPU output with `std::merge` or `std::sort` exactly, and his Q1 test list is thorough: empty A, empty B, 1 + 1, skewed splits, heavy duplicates, and float keys. The gaps are in Q2 and Q3, and in tooling.

| Gap | Where | Why it matters |
|---|---|---|
| The split was always \|A\| = d / 2 | Q2a, Q3 | Splits such as \|A\| = 0, 1 or d - 1 test the edges of the diagonal search. A bug there would never show with an even split |
| Keys were always wide random values | Q2a, Q2b, Q3 | Ties are where A must win (stability). With keys drawn from 0 to 50 million, ties are rare. Q1 had a duplicates case, but Q2 and Q3 did not |
| No "all of A below all of B" or "all of B below all of A" inputs | Q2a, Q3 | These force one array to be used up first, the case where an off-by-one in the window or the search shows up |
| Q3 sizes never near the window size of 1280 | Q3 | The sliding window is the code most likely to break at its boundaries: one window, slightly more than one, a remainder of one element. His smallest size was 200,000 |
| Q3 stopped at 100 million elements | Q3 | We added sizes up to 2^29 (537 million), and his `int` indices mean anything at 2^31 or above would overflow. That limit is not documented in his code |
| No compute-sanitizer runs | All | An out-of-bounds read can return the right answer by luck. Memcheck, racecheck and synccheck catch out-of-bounds accesses, shared-memory races and barrier misuse that an output comparison cannot see |
| No warm-up, mean instead of median, one pass only | Timing | His averages included the GPU clocking up, which caused the 110 GB/s dip between 10M and 40M. We warm the GPU for 3 s, take the median of 20 launches, and run the sizes in both orders |

The unified harness (`check_and_time.cu`, through `make verify`, `make sanitize` and `make sweep`) adds all of these checks. His kernels passed every one: 1011 of 1011 verify cases, and zero errors from all three sanitizer tools. So the gaps were in the testing, not in his code.
