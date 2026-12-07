# L4 Results

Koshik ran `scripts/` on an NVIDIA L4 (sm_89, driver 580.82.07, CUDA 13.0) at commit 9604073 on main. All builds used `nvcc -O3 -arch=sm_89`. Each sweep ran twice, once forward and once in reverse order, and the two passes agree within about 1 to 3 percent. Times are medians in ms.

The raw CSVs and the plots in `results/l4/` and `results/figures/l4/` were not in the repo when we wrote this. These numbers come from the run log Koshik shared.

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

## Part 3: two-stage merge

| d | Naive ms | Two-stage kernel ms | Two-stage total ms | GB/s | Speedup |
|---|---|---|---|---|---|
| 20M | 1.1615 | 0.6799 | 0.7435 | 228.90 | 1.06x |
| 40M | 2.4878 | 1.3436 | 1.4799 | 234.59 | 1.08x |
| 60M | 4.2904 | 1.9527 | 2.2212 | 243.17 | 1.13x |
| 80M | 6.1299 | 2.6414 | 2.9918 | 240.27 | 1.12x |
| 100M | 8.7755 | 3.3011 | 3.7034 | 240.64 | 1.11x |

We take the column meanings from the Part 3 output header, which the log did not include. The "Speedup" column is copied from the program's own output.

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

## Differences from the slide deck

The deck was built from the figures in Koshik's guide, before this run existed.

1. The slide 6 callout says we are 1.05x to 1.06x faster than Thrust (3.70 ms). Measured, we are 1.10x faster at 100M (3.44 versus 3.80 ms) and 1.26x faster at 10M.
2. The slide 6 notes say Thrust wins at 5M (0.058 versus 0.066 ms). This run never shows Thrust winning. At 4M we take 0.066 ms and Thrust takes 0.140 ms.
