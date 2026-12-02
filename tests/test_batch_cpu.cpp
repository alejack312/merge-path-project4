// test_batch_cpu.cpp — checks the Q2a batch merge on a CPU, no GPU needed.
//
// Plays the whole mergeSmallBatch_k grid serially: every block, every thread,
// the same Qt / tidx / gbx indexing and grid-stride loop the kernel will use.
// Each case checks two things:
//   1. every output slot of every pair is written exactly once (coverage), and
//   2. each merged pair equals std::merge of its A_i and B_i (cpu_merge).
//
// Build:  g++ -O2 -std=c++17 -Wall -Wextra -I common tests/test_batch_cpu.cpp -o test_batch
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "batch_merge.cuh"
#include "check.h"
#include "cpu_ref.h"
#include "data_gen.h"

/**
 * @brief Runs the Q2a grid serially and writes each thread's output slot.
 * @param M          Flat input: N pairs of size d, each laid out [A_i | B_i].
 * @param N          Number of pairs.
 * @param d          Size of each pair.
 * @param nA         Size of each A_i.
 * @param numBlocks  Emulated grid size (may be too small or too large for N).
 * @param writes     Out: how many times each output slot was written.
 * @return           The flat output, N pairs of size d.
 */
static std::vector<int> run_grid(const std::vector<int>& M, size_t N, size_t d, size_t nA,
                                 size_t numBlocks, std::vector<int>& writes)
{
    const size_t ppb = batch_ppb(d);
    const size_t tpb = batch_tpb(d);
    std::vector<int> out(N * d, -1);
    writes.assign(N * d, 0);

    for (size_t block = 0; block < numBlocks; ++block) {
        // Blocks whose first pair is already past N do no work at all; skipping
        // them keeps the 65535-block case fast without changing the result.
        if (block * ppb >= N) break;
        for (size_t t = 0; t < tpb; ++t) {
            const size_t Qt   = t / d;   // pair within this block
            const size_t tidx = t % d;   // output slot within that pair
            // Grid-stride loop: the whole grid covers numBlocks * ppb pairs per step.
            for (size_t gbx = Qt + block * ppb; gbx < N; gbx += numBlocks * ppb) {
                out[gbx * d + tidx] = merge_batch_element(M.data(), d, nA, gbx, tidx);
                ++writes[gbx * d + tidx];
            }
        }
    }
    return out;
}

int main()
{
    const unsigned seed = 20261202;
    std::mt19937 rng(seed);
    std::printf("seed %u\n", seed);

    const size_t N = 1001;           // not a multiple of ppb for most d
    const int maxKey = 50;           // small key range -> many ties (A must win)
    const size_t ds[] = {1, 2, 3, 5, 100, 513, 1000, 1024};
    int failures = 0, cases = 0;

    for (size_t d : ds) {
        const size_t ppb = batch_ppb(d);
        const size_t exact = (N + ppb - 1) / ppb;   // blocks needed with no striding
        const size_t blockCounts[] = {1, 7, exact, 3 * exact, 65535};
        const size_t nAs[] = {0, d / 2, std::uniform_int_distribution<size_t>(0, d)(rng), d};

        for (size_t nA : nAs) {
            // Build N pairs and the expected output from std::merge.
            std::vector<int> M, want;
            M.reserve(N * d);
            want.reserve(N * d);
            for (size_t i = 0; i < N; ++i) {
                std::vector<int> A = random_sorted(nA, maxKey, rng);
                std::vector<int> B = random_sorted(d - nA, maxKey, rng);
                M.insert(M.end(), A.begin(), A.end());
                M.insert(M.end(), B.begin(), B.end());
                std::vector<int> ref = cpu_merge(A, B);
                want.insert(want.end(), ref.begin(), ref.end());
            }

            for (size_t nb : blockCounts) {
                std::vector<int> writes;
                std::vector<int> got = run_grid(M, N, d, nA, nb, writes);
                const std::string label = "d=" + std::to_string(d) + " nA=" + std::to_string(nA) +
                                          " blocks=" + std::to_string(nb);
                ++cases;

                bool covered = true;
                for (size_t s = 0; s < writes.size(); ++s) {
                    if (writes[s] != 1) {
                        std::printf("FAIL %s: slot %zu written %d times\n", label.c_str(), s, writes[s]);
                        covered = false;
                        break;
                    }
                }
                if (!covered || !check_equal(label.c_str(), got, want)) ++failures;
            }
        }
    }

    std::printf("%d / %d cases passed\n", cases - failures, cases);
    return failures == 0 ? 0 : 1;
}
