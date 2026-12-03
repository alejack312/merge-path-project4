// q3_merge_large.cu — Q3: merge two large sorted arrays with many blocks (Merge Path, tiled).
//
// Two kernels share one interface, aSplit[] (contract: common/q3_split.cuh and
// .planning/phases/04-q3-large-partitioned-merge/04-INTERFACE.md):
//   partition_k   (Koshik)    one diag_search per tile boundary -> aSplit[0..numTiles]
//   mergeLarge_k  (Alejandro) one block per tile, Q3_TILE threads, merges its slice in shared memory
//
// STUB (04-01 Task 2). Every mode prints TODO and exits 0. A TODO is not a PASS:
// scripts/final_sweep.sh marks a kernel verified only when its output has PASS
// and no FAIL, so this stub is recorded as verified=0.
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

#include "cpu_ref.h"
#include "csv_log.h"
#include "cuda_utils.h"
#include "data_gen.h"
#include "merge_path.cuh"
#include "q3_split.cuh"

// ---- partition stage (Koshik) ----
// 04-02: partition_k, naiveMerge_k (src/q3_partition.cuh), aSplit allocation (row 4),
// and run_partition_only().

// ---- merge stage (Alejandro) ----
// 04-03: mergeLarge_k (src/q3_merge_tile.cuh), run_verify(quick), largest-d run.
// 04-04: run_sweep(warmupMs, reverse, csvPath).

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
        std::printf("TODO --verify%s: mergeLarge_k not written yet (04-03)\n", quick ? " --quick" : "");
        break;
    case Mode::PartitionOnly:
        std::printf("TODO --partition-only: partition_k not written yet (04-02)\n");
        break;
    case Mode::Sweep:
        std::printf("TODO --sweep (warmup %d ms%s, csv %s): not written yet (04-04)\n", warmupMs,
                    reverse ? ", reverse" : "", csvPath ? csvPath : "none");
        break;
    }
    return 0;
}
