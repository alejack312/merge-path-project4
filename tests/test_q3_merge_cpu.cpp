// test_q3_merge_cpu.cpp — CPU emulation of the Q3 tiled merge (04-03 Task 1), no GPU needed.
//
// Plays partition_k with ref_split() (a host stand-in: diag_search on each tile
// diagonal) and mergeLarge_k with emulate_merge_tile() (every block b and thread t
// serially, staging each tile's A and B slices into local "shared" arrays exactly
// as the kernel will). The contract comes only from common/q3_split.cuh.
//
// Test plan (behavioural, unit + integration level):
//   expected things happen   output == std::merge for the whole size/split/key matrix
//   unexpected things do not  no output slot written twice or left unwritten (writes[]),
//                             no tile larger than Q3_TILE, no slice outside [0, nA]/[0, nB]
//   contract properties       aSplit[0] = 0, aSplit[last] = nA, aSplit non-decreasing,
//                             tile b covers min(T, d - b*T) outputs
//   errors are reported       a FAIL line gives the first bad index, its tile idx / T
//                             and idx % T, so a seam bug (idx % T == 0) is obvious
//   test the test             --self-test runs a deliberately broken tile
//                             (b1 derived from a0) and must see FAIL
// Not covered here (needs the GPU): races, __syncthreads placement, d >= 2^32.
//
// Build:  g++ -O2 -std=c++17 -Wall -Wextra -I common tests/test_q3_merge_cpu.cpp -o test_q3_merge_cpu
// Run:    ./test_q3_merge_cpu            (exit 0 iff every case passes)
//         ./test_q3_merge_cpu --self-test (exit 0 iff the broken tile is caught)
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "cpu_ref.h"
#include "data_gen.h"
#include "merge_path.cuh"
#include "q3_split.cuh"

/// When true, emulate_merge_tile() uses a wrong b1 (from a0) to prove the test can fail.
static bool g_break_tile = false;

/**
 * @brief Host stand-in for partition_k: one diag_search per tile boundary.
 * @return aSplit with q3_num_tiles + 1 entries, as the contract specifies.
 */
static std::vector<split_t> ref_split(const std::vector<int>& A, const std::vector<int>& B)
{
    const size_t nA = A.size(), nB = B.size();
    std::vector<split_t> aSplit(q3_num_tiles(nA, nB) + 1);
    for (size_t e = 0; e < aSplit.size(); ++e)
        aSplit[e] = diag_search(A.data(), nA, B.data(), nB, q3_tile_diag(e, nA, nB));
    return aSplit;
}

/// Result of one emulated run: the output and how many times each slot was written.
struct Emulated {
    std::vector<int> out;
    std::vector<int> writes;
    std::string tileError;  ///< first tile-size violation, empty if none
};

/**
 * @brief Emulates mergeLarge_k: grid = numTiles blocks, block = Q3_TILE threads.
 *
 * Mirrors the kernel body: read a0/a1, derive b0/b1, stage slices, guard
 * t < tileN for the last partial tile, write out[tile_diag(b) + t].
 */
static Emulated emulate_merge_tile(const std::vector<int>& A, const std::vector<int>& B,
                                   const std::vector<split_t>& aSplit)
{
    const size_t nA = A.size(), nB = B.size(), d = nA + nB;
    const size_t numTiles = q3_num_tiles(nA, nB);
    Emulated r{std::vector<int>(d, -1), std::vector<int>(d, 0), ""};
    std::vector<int> As, Bs;  // the block's "shared memory"

    for (size_t b = 0; b < numTiles; ++b) {
        const size_t diag0 = q3_tile_diag(b, nA, nB), diag1 = q3_tile_diag(b + 1, nA, nB);
        const size_t a0 = aSplit[b], a1 = aSplit[b + 1];
        const size_t b0 = diag0 - a0;
        const size_t b1 = g_break_tile ? diag1 - a0 : diag1 - a1;
        const size_t lenA = a1 - a0, lenB = b1 - b0, tileN = lenA + lenB;

        const size_t wantN = (d - b * Q3_TILE < size_t(Q3_TILE)) ? d - b * Q3_TILE : Q3_TILE;
        if (tileN != wantN || lenA > size_t(Q3_TILE) || lenB > size_t(Q3_TILE) ||
            a1 > nA || b1 > nB || a0 > a1 || b0 > b1) {
            if (r.tileError.empty()) {
                char buf[200];
                std::snprintf(buf, sizeof buf,
                              "tile %zu: a=[%zu,%zu) b=[%zu,%zu) tileN=%zu, expected %zu",
                              b, a0, a1, b0, b1, tileN, wantN);
                r.tileError = buf;
            }
            continue;  // out-of-range slice: do not read past A or B
        }

        As.assign(A.begin() + a0, A.begin() + a1);
        Bs.assign(B.begin() + b0, B.begin() + b1);
        for (size_t t = 0; t < size_t(Q3_TILE); ++t) {
            if (t >= tileN) continue;  // the active guard
            const size_t idx = diag0 + t;
            r.out[idx] = merge_path_element(As.data(), lenA, Bs.data(), lenB, t);
            ++r.writes[idx];
        }
    }
    return r;
}

/// Number of failed cases; main() returns nonzero if any failed.
static int failures = 0;

/// Prints FAIL with the seam diagnostics for flat index idx.
static void fail_at(const std::string& label, const char* what, size_t idx)
{
    std::printf("FAIL %s: %s at index %zu (tile %zu, idx %% T = %zu)\n", label.c_str(), what,
                idx, idx / Q3_TILE, idx % Q3_TILE);
    ++failures;
}

/**
 * @brief Runs one case end to end and prints a single PASS or FAIL line.
 */
static void run(const std::string& label, const std::vector<int>& A, const std::vector<int>& B)
{
    const size_t nA = A.size(), nB = B.size();
    const std::vector<split_t> aSplit = ref_split(A, B);

    // Contract properties of aSplit itself.
    if (aSplit.size() != q3_num_tiles(nA, nB) + 1 || aSplit.front() != 0 || aSplit.back() != nA) {
        std::printf("FAIL %s: aSplit size %zu, first %zu, last %zu (expected %zu, 0, %zu)\n",
                    label.c_str(), aSplit.size(), aSplit.front(), aSplit.back(),
                    q3_num_tiles(nA, nB) + 1, nA);
        ++failures;
        return;
    }
    for (size_t e = 1; e < aSplit.size(); ++e) {
        if (aSplit[e] < aSplit[e - 1]) {
            std::printf("FAIL %s: aSplit decreases at entry %zu\n", label.c_str(), e);
            ++failures;
            return;
        }
    }

    const Emulated r = emulate_merge_tile(A, B, aSplit);
    if (!r.tileError.empty()) {
        std::printf("FAIL %s: %s\n", label.c_str(), r.tileError.c_str());
        ++failures;
        return;
    }
    for (size_t i = 0; i < r.writes.size(); ++i) {
        if (r.writes[i] != 1) {
            fail_at(label, r.writes[i] == 0 ? "slot never written" : "slot written twice", i);
            return;
        }
    }
    const std::vector<int> want = cpu_merge(A, B);
    for (size_t i = 0; i < want.size(); ++i) {
        if (r.out[i] != want[i]) {
            fail_at(label, "value differs from std::merge", i);
            return;
        }
    }
    std::printf("PASS %s\n", label.c_str());
}

/// A sorted run of n consecutive keys starting at first (for the disjoint-range cases).
static std::vector<int> iota_from(size_t n, int first)
{
    std::vector<int> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = first + int(i);
    return v;
}

/**
 * @brief Runs the 04-03 matrix, or the deliberate-bug self-test with --self-test.
 * @return 0 if every case passes (normal run) or if a failure was seen (self-test).
 */
int main(int argc, char** argv)
{
    const bool selfTest = argc > 1 && std::strcmp(argv[1], "--self-test") == 0;
    g_break_tile = selfTest;

    const unsigned seed = 20261203;
    std::mt19937 rng(seed);
    std::printf("seed %u, Q3_TILE %d%s\n", seed, Q3_TILE, selfTest ? ", SELF-TEST (broken tile)" : "");

    const size_t T = Q3_TILE;
    std::vector<int> empty;

    // Base cases: nothing to merge, and a single element on either side.
    run("d=0", empty, empty);
    run("d=1 nA=1", {7}, empty);
    run("d=1 nA=0", empty, {7});
    // Every key equal: the tie rule decides every boundary.
    run("all equal d=3T+5", std::vector<int>(T + 2, 4), std::vector<int>(2 * T + 3, 4));

    // Main matrix: d crosses 0, 1 and many tiles and lands on and around tile seams.
    const size_t ds[] = {1, T - 1, T, T + 1, 2 * T, 3 * T + 17, 10 * Q3_TILE + 1};
    for (size_t d : ds) {
        std::uniform_int_distribution<size_t> pick(0, d);
        for (size_t nA : {size_t(0), d, d / 2, d / 4, pick(rng)}) {
            for (int maxKey : {3, 1000000}) {
                auto A = random_sorted(nA, maxKey, rng);
                auto B = random_sorted(d - nA, maxKey, rng);
                run("d=" + std::to_string(d) + " nA=" + std::to_string(nA) +
                        " keys<=" + std::to_string(maxKey), A, B);
            }
        }
        // Disjoint ranges: one whole input comes before the other.
        const size_t h = d / 2;
        run("d=" + std::to_string(d) + " all A < all B", iota_from(h, 0), iota_from(d - h, 1 << 20));
        run("d=" + std::to_string(d) + " all B < all A", iota_from(h, 1 << 20), iota_from(d - h, 0));
    }

    if (selfTest) {
        std::printf(failures ? "SELF-TEST OK: broken tile caught (%d failing cases)\n"
                             : "SELF-TEST BROKEN: the broken tile passed every case\n", failures);
        return failures ? 0 : 1;
    }
    std::printf("%s: %d failing case(s)\n", failures ? "FAIL" : "ALL PASS", failures);
    return failures ? 1 : 0;
}
