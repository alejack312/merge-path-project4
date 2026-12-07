// q3_merge_large.cu — Q3: merge two large sorted arrays with many blocks (Merge Path, tiled).
//
// Two kernels share one interface, aSplit[] (contract: common/q3_split.cuh and
// .planning/phases/04-q3-large-partitioned-merge/04-INTERFACE.md):
//   partition_k   (Koshik)    one diag_search per tile boundary -> aSplit[0..numTiles]
//   mergeLarge_k  (Alejandro) one block per tile, Q3_TILE threads, merges its slice in shared memory
//
// --verify is implemented (host reference aSplit). --partition-only and --sweep
// are still stubs: each reports the missing deliverable and exits with failure.
//
// File ownership, so 04-02 and 04-03 can run in parallel without merge conflicts:
//   argv dispatch + merge stage: Alejandro. Partition stage: Koshik.
//   Need a new flag? Ask the dispatch owner to add it; do not edit the other section.
//
// Build:  make -f Makefile -f q3.mk q3 SM=75   (q3.mk arrives with 04-04)
//    or:  nvcc -O3 -std=c++17 -lineinfo -arch=sm_75 -Icommon src/q3_merge_large.cu -o q3
// Usage:  ./q3 [--verify [--quick] | --partition-only | --sweep [--warmup-ms W] [--reverse] [--csv PATH]] [--seed S]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "q3_split.cuh"
#include "q3_merge_tile.cuh"
#include "check.h"
#include "cpu_ref.h"
#include "cuda_utils.h"
#include "data_gen.h"

// ---- partition stage (Koshik) ----
// 04-02: partition_k, naiveMerge_k (src/q3_partition.cuh), aSplit allocation (row 4),
// and run_partition_only().

// ---- merge stage (Alejandro) ----
// 04-03: mergeLarge_k (src/q3_merge_tile.cuh), run_verify(quick), largest-d run.
// 04-04: run_sweep(warmupMs, reverse, csvPath).

/// Host stand-in for partition_k: one diag_search per tile boundary (same as the CPU test).
static std::vector<split_t> ref_split(const std::vector<int>& A, const std::vector<int>& B)
{
    const size_t nA = A.size(), nB = B.size();
    std::vector<split_t> s(q3_num_tiles(nA, nB) + 1);
    for (size_t e = 0; e < s.size(); ++e)
        s[e] = diag_search(A.data(), nA, B.data(), nB, q3_tile_diag(e, nA, nB));
    return s;
}

/**
 * @brief Runs mergeLarge_k on (A, B) with the host reference aSplit and returns the output.
 * TODO(04-02 integration): add a second pass where Koshik's partition_k computes aSplit on the GPU.
 */
static std::vector<int> gpu_merge_large(const std::vector<int>& A, const std::vector<int>& B)
{
    const size_t nA = A.size(), nB = B.size(), d = nA + nB;
    const std::vector<split_t> split = ref_split(A, B);
    int *dA = nullptr, *dB = nullptr, *dOut = nullptr;
    split_t* dSplit = nullptr;
    // Allocate at least one element so an empty side still gets a valid pointer.
    CUDA_CHECK(cudaMalloc(&dA, (nA ? nA : 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dB, (nB ? nB : 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dOut, (d ? d : 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dSplit, split.size() * sizeof(split_t)));
    if (nA) CUDA_CHECK(cudaMemcpy(dA, A.data(), nA * sizeof(int), cudaMemcpyHostToDevice));
    if (nB) CUDA_CHECK(cudaMemcpy(dB, B.data(), nB * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dSplit, split.data(), split.size() * sizeof(split_t), cudaMemcpyHostToDevice));

    const size_t numTiles = q3_num_tiles(nA, nB);
    if (numTiles) {
        mergeLarge_k<<<unsigned(numTiles), Q3_TILE>>>(dA, nA, dB, nB, dSplit, dOut);
        CUDA_CHECK_LAUNCH();
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    std::vector<int> out(d);
    if (d) CUDA_CHECK(cudaMemcpy(out.data(), dOut, d * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dOut));
    CUDA_CHECK(cudaFree(dSplit));
    return out;
}

/// Compares got with want; on a mismatch prints the index, its tile and its position in the tile.
static bool check_case(const std::string& label, const std::vector<int>& got, const std::vector<int>& want)
{
    if (got.size() == want.size())
        for (size_t i = 0; i < want.size(); ++i)
            if (got[i] != want[i]) {
                std::printf("FAIL %s: index %zu (tile %zu, idx %% T = %zu) got %d expected %d\n",
                            label.c_str(), i, i / Q3_TILE, i % Q3_TILE, got[i], want[i]);
                return false;
            }
    return check_equal(label.c_str(), got, want);
}

/**
 * @brief --verify: size/split/key matrix against std::merge, then (full mode) the largest d that fits.
 * @return Number of failed cases.
 */
static int run_verify(bool quick, unsigned seed)
{
    std::mt19937 rng(seed);
    const size_t T = Q3_TILE;
    const std::vector<size_t> ds = quick
        ? std::vector<size_t>{T - 1, T, T + 1, 3 * T + 17, size_t(1) << 20}
        : std::vector<size_t>{1, T - 1, T, T + 1, 2 * T, 3 * T + 17, 10 * T + 1, size_t(1) << 20};
    const int keyMaxes[] = {3, 1000000};
    int fails = 0;

    for (size_t d : ds) {
        std::uniform_int_distribution<size_t> pick(0, d);
        const size_t splits[] = {0, d, d / 2, d / 4, pick(rng)};
        for (size_t nA : splits)
            for (int km : keyMaxes) {
                std::vector<int> A = random_sorted(nA, km, rng), B = random_sorted(d - nA, km, rng);
                const std::string label = "d=" + std::to_string(d) + " nA=" + std::to_string(nA) +
                                          " keys<=" + std::to_string(km);
                fails += !check_case(label, gpu_merge_large(A, B), cpu_merge(A, B));
            }
        // Disjoint ranges: every A < every B, then every B < every A.
        const size_t half = d / 2;
        std::vector<int> lo(half), hi(d - half);
        for (size_t i = 0; i < lo.size(); ++i) lo[i] = int(i);
        for (size_t i = 0; i < hi.size(); ++i) hi[i] = int(half + i);
        fails += !check_case("d=" + std::to_string(d) + " A<B", gpu_merge_large(lo, hi), cpu_merge(lo, hi));
        fails += !check_case("d=" + std::to_string(d) + " B<A", gpu_merge_large(hi, lo), cpu_merge(hi, lo));
    }

    if (!quick) {
        // Largest d: A, B, out (4 B each) plus aSplit within 80% of free device memory.
        // Capped at 2^28 so the full std::merge compare fits in host RAM (4 vectors of 1 GiB).
        size_t freeB = 0, totalB = 0;
        CUDA_CHECK(cudaMemGetInfo(&freeB, &totalB));
        const double perElem = 3.0 * sizeof(int) + double(sizeof(split_t)) / Q3_TILE;
        size_t d = size_t(0.8 * double(freeB) / perElem);
        const size_t cap = size_t(1) << 28;
        if (d > cap) d = cap;
        d -= d % T;
        std::printf("largest-d: free %zu MiB, d = %zu, full std::merge compare\n", freeB >> 20, d);
        std::vector<int> A = random_sorted(d / 2, 1000000, rng), B = random_sorted(d - d / 2, 1000000, rng);
        fails += !check_case("largest d=" + std::to_string(d), gpu_merge_large(A, B), cpu_merge(A, B));
    }
    std::printf("aSplit source: host reference (partition_k not yet integrated)\n");
    std::printf("%s: %d failed case(s)\n", fails ? "FAIL" : "PASS", fails);
    return fails;
}

// ---- argv dispatch (Alejandro) ----

/// What the command line asked for.
enum class Mode { Verify, PartitionOnly, Sweep };

static void usage(const char* prog)
{
    std::printf("usage: %s [--verify [--quick] | --partition-only | "
                "--sweep [--warmup-ms W] [--reverse] [--csv PATH]] [--seed S]\n", prog);
}

int main(int argc, char** argv)
{
    Mode mode = Mode::Verify;
    bool quick = false, reverse = false;
    int warmupMs = 3000;
    unsigned seed = 12345;
    const char* csvPath = nullptr;

    for (int a = 1; a < argc; ++a) {
        if (!std::strcmp(argv[a], "--verify")) mode = Mode::Verify;
        else if (!std::strcmp(argv[a], "--partition-only")) mode = Mode::PartitionOnly;
        else if (!std::strcmp(argv[a], "--sweep")) mode = Mode::Sweep;
        else if (!std::strcmp(argv[a], "--quick")) quick = true;
        else if (!std::strcmp(argv[a], "--reverse")) reverse = true;
        else if (!std::strcmp(argv[a], "--warmup-ms") && a + 1 < argc) warmupMs = std::atoi(argv[++a]);
        else if (!std::strcmp(argv[a], "--csv") && a + 1 < argc) csvPath = argv[++a];
        else if (!std::strcmp(argv[a], "--seed") && a + 1 < argc) seed = unsigned(std::strtoul(argv[++a], nullptr, 10));
        else {
            usage(argv[0]);
            return 1;
        }
    }

    std::printf("seed %u, Q3_TILE %d\n", seed, Q3_TILE);
    switch (mode) {
    case Mode::Verify:
        print_device_info();
        return run_verify(quick, seed) ? EXIT_FAILURE : EXIT_SUCCESS;
    case Mode::PartitionOnly:
        std::fprintf(stderr, "Q3 --partition-only. This deliverable hasn't been implemented yet.\n");
        break;
    case Mode::Sweep:
        std::fprintf(stderr,
                     "Q3 --sweep (warmup %d ms%s, csv %s). This deliverable hasn't been implemented yet.\n",
                     warmupMs, reverse ? ", reverse" : "", csvPath ? csvPath : "none");
        break;
    }
    return EXIT_FAILURE;
}
