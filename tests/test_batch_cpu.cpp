// test_batch_cpu.cpp — checks the Q2a batch merge on a CPU, no GPU needed.
//
// Plays the whole mergeSmallBatch_k grid serially: every block, every thread,
// the same Qt / tidx / gbx indexing and grid-stride loop the kernel will use.
// Each case checks two things:
//   1. every output slot of every pair is written exactly once (coverage), and
//   2. each merged pair equals std::merge of its A_i and B_i (cpu_merge).
//
// Build:  g++ -O2 -std=c++17 -Wall -Wextra -I common tests/test_batch_cpu.cpp -o test_batch
#include <array>
#include <cstdio>
#include <random>
#include <string>
#include <utility>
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
 * @param nA         Length of A_i for each pair i.
 * @param numBlocks  Emulated grid size (may be too small or too large for N).
 * @param tpb        Emulated threads per block, a positive multiple of d.
 * @param writes     Out: how many times each output slot was written.
 * @return           The flat output, N pairs of size d.
 */
static std::vector<int> run_grid(const std::vector<int>& M, size_t N, size_t d,
                                 const std::vector<size_t>& nA,
                                 size_t numBlocks, size_t tpb, std::vector<int>& writes)
{
    const size_t ppb = tpb / d;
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
                out[gbx * d + tidx] = merge_batch_element(M.data(), d, nA.data(), gbx, tidx);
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
    const size_t ds[] = {1, 2, 3, 4, 5, 100, 513, 1000, 1024};
    int failures = 0, cases = 0;

    for (size_t d : ds) {
        const size_t ppb = batch_ppb(d);
        const size_t exact = (N + ppb - 1) / ppb;   // blocks needed with no striding
        const size_t tpb = batch_tpb(d);
        const std::pair<size_t, size_t> launches[] = {
            {1, tpb}, {7, tpb}, {exact, tpb}, {3 * exact, tpb}, {65535, tpb},
            {N, d}, {7, d},
        };
        const std::array<size_t, 4> uniformSplits = {
            0, d / 2, std::uniform_int_distribution<size_t>(0, d)(rng), d
        };

        for (size_t splitCase = 0; splitCase <= uniformSplits.size(); ++splitCase) {
            const bool mixed = splitCase == uniformSplits.size();
            const std::string splitLabel = mixed ? "mixed splits"
                : "nA=" + std::to_string(uniformSplits[splitCase]);
            // Build N pairs and the expected output from std::merge.
            std::vector<size_t> nA(N);
            std::vector<int> M, want;
            M.reserve(N * d);
            want.reserve(N * d);
            for (size_t i = 0; i < N; ++i) {
                nA[i] = uniformSplits[mixed ? i % uniformSplits.size() : splitCase];
                std::vector<int> A = random_sorted(nA[i], maxKey, rng);
                std::vector<int> B = random_sorted(d - nA[i], maxKey, rng);
                M.insert(M.end(), A.begin(), A.end());
                M.insert(M.end(), B.begin(), B.end());
                std::vector<int> ref = cpu_merge(A, B);
                want.insert(want.end(), ref.begin(), ref.end());
            }

            for (const auto& [blocks, threads] : launches) {
                std::vector<int> writes;
                std::vector<int> got = run_grid(M, N, d, nA, blocks, threads, writes);
                const std::string label = "d=" + std::to_string(d) + " " + splitLabel +
                    " blocks=" + std::to_string(blocks) + " tpb=" + std::to_string(threads);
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
