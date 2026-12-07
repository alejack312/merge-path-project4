# L4 Results

Koshik ran `scripts/` on an NVIDIA L4 (sm_89, driver 580.82.07, CUDA 13.0) at commit 9604073 on main. All builds used `nvcc -O3 -arch=sm_89`. Each sweep ran twice, once forward and once in reverse order, and the two passes agree within about 1 to 3 percent. Times are medians in ms.

The raw CSVs, logs and plots are in `results/l4/` and `results/figures/l4/`.

## Correctness

| Check | Result |
|---|---|
| `check_and_time` verify (seed 20261207, up to d = 536870912) | 1013 of 1013 passed |
| compute-sanitizer memcheck (quick set) | 514 of 514 passed, 0 errors |
| compute-sanitizer racecheck (quick set) | 514 of 514 passed, 0 hazards |
| compute-sanitizer third pass (quick set) | 514 of 514 passed, 0 errors |
| Part 3 self-test | all tests passed |

## Q1: single small merge (N = 1)

Time stays flat at about 0.0051 ms from d = 2 to d = 1024. The kernel is bound by launch overhead at these sizes, so time per element falls as 1/d.

## Q2: batched merge (N = 50000)

| d | q2a ms | q2a ns/elem | q2b ms | q2b ns/elem |
|---|---|---|---|---|
| 2 | 0.0061 | 0.061 | 0.0066 | 0.066 |
| 16 | 0.0189 | 0.024 | 0.0399 | 0.050 |
| 64 | 0.0686 | 0.021 | 0.2212 | 0.069 |
| 128 | 0.1920 | 0.030 | 0.5632 | 0.088 |
| 256 | 0.4557 | 0.036 | 1.4029 | 0.110 |
| 512 | 0.9288 | 0.036 | 3.2399 | 0.127 |
| 513 | 1.0742 | 0.042 | 3.6920 | 0.144 |
| 1024 | 2.2825 | 0.045 | 8.1802 | 0.160 |

- q2a is cheapest per element around d = 64.
- Both variants jump from d = 512 to d = 513, which matches a power-of-two tiling boundary.
- q2b costs about 3 to 4 times as much as q2a at large d.

## Q3: large merge versus `thrust::merge` (N = 1)

| d | Thrust ms | Ours ms | Speedup |
|---|---|---|---|
| 65536 | 0.0215 | 0.0113 | 1.90x |
| 262144 | 0.1126 | 0.0123 | 9.15x |
| 1048576 | 0.1167 | 0.0236 | 4.94x |
| 4194304 | 0.1393 | 0.0655 | 2.13x |
| 10000000 | 0.4582 | 0.3625 | 1.26x |
| 33554432 | 1.3348 | 1.1704 | 1.14x |
| 100000000 | 3.8026 | 3.4442 | 1.10x |
| 268435456 | 10.1371 | 9.2897 | 1.09x |
| 536870912 | 20.1907 | 18.4248 | 1.10x |

- Our merge is faster than Thrust at every size we measured.
- From 262K to 4M elements Thrust has a floor of about 0.11 ms, which is where our largest margins come from.
- At large d we hold about 0.034 ns per element, or roughly 233 GB/s if each element costs 8 bytes of traffic (one read and one write).

## Part 3: two-stage merge (`part3_merge_big.cu`)

The int-key table from `results/l4/part3_l4.log` is below. Part is the partition kernel, Mrg is the merge kernel and 2Stg is their sum. vsThrst is Thrst divided by 2Stg. The float-key table in the same log is within a few percent of this one.

| d | Naive ms | 2Stg ms | Thrust ms | GB/s | vs Thrust |
|---|---|---|---|---|---|
| 200K | 0.0096 | 0.0167 | 0.0227 | 95.86 | 1.36x |
| 1M | 0.0390 | 0.0261 | 0.0289 | 306.41 | 1.11x |
| 2M | 0.0810 | 0.0403 | 0.0359 | 396.56 | 0.89x |
| 5M | 0.2391 | 0.0813 | 0.0556 | 492.01 | 0.68x |
| 10M | 0.5566 | 0.3643 | 0.3725 | 219.58 | 1.02x |
| 20M | 1.1512 | 0.7143 | 0.7449 | 223.98 | 1.04x |
| 100M | 8.0347 | 3.3484 | 3.7080 | 238.92 | 1.11x |

- The two-stage merge beats the naive merge by 1.5 to 2.9 times from 1M up.
- Thrust wins at 2M and 5M. At those sizes both inputs and the output fit in the L4's 48 MB L2 cache, so the effective bandwidth goes past DRAM peak and Thrust's single fused pass gains more than our two kernels do.
- From 10M up, everything runs out of DRAM at about 220 to 240 GB/s and the two-stage merge is 1.02 to 1.13 times faster than Thrust.

Memory mode comparison:

| Mode | ms | GB/s |
|---|---|---|
| Two-stage, data in GPU memory, kernel only | 0.716 | 223.58 |
| Two-stage, pageable H2D + kernel + D2H | 34.442 | 4.65 |
| Two-stage, pinned H2D + kernel + D2H | 13.227 | 12.10 |
| Two-stage, mapped zero-copy | 11.255 | 14.22 |
| Naive, data in GPU memory, kernel only | 1.163 | 137.62 |
| Naive, mapped zero-copy | 132.885 | 1.20 |

- Pinned memory is 2.6 times faster than pageable memory.
- Mapped zero-copy is the fastest end-to-end path for the two-stage merge. The naive merge is far slower with mapped memory, because its scattered reads each cross PCIe.

## Two harnesses, two Thrust results

`check_and_time` (the Q3 sweep) and `part3` both time Thrust, and they disagree at small sizes. In the Q3 sweep, Thrust has a floor of about 0.11 ms from 262K to 4M, and our merge wins at every size. In `part3`, Thrust takes 0.056 ms at 5M and beats the two-stage merge. The two programs use different kernels on our side, and they warm up and reuse buffers differently. We have not yet found which difference explains the gap, so we should quote each result with its harness.

At 10M and above the two harnesses agree: Thrust takes about 3.70 to 3.80 ms at 100M, and we are 1.10 to 1.11 times faster.

## Differences from the slide deck

The deck was built from the figures in Koshik's guide, before this run existed.

1. The slide 6 callout says we are 1.05x to 1.06x faster than Thrust (3.70 ms). Measured at 100M, we are 1.10x to 1.11x faster in both harnesses. At 20M, `part3` measures 1.04x to 1.06x.
2. The slide 6 notes say Thrust wins at 5M (0.058 versus 0.066 ms). `part3` confirms the direction (0.056 versus 0.081 ms for int keys). The Q3 sweep does not. The notes should name the harness.
