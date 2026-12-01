// test_merge_path_cpu.cpp — checks the diagonal search on a CPU, no GPU needed.
//
// For each case it plays every "thread" k = 0 .. |A|+|B|-1 serially, exactly as
// the Q1 kernel will, and compares the result with std::merge. Covers the
// HARN-03 edge-case suite.
//
// Build:  g++ -O2 -std=c++17 -Wall -Wextra -I common tests/test_merge_path_cpu.cpp -o test_cpu
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "check.h"
#include "cpu_ref.h"
#include "data_gen.h"
#include "merge_path.cuh"

/**
 * @brief Merges A and B by playing every GPU "thread" k serially, as the Q1 kernel will.
 * @param A  Sorted first input.
 * @param B  Sorted second input.
 * @return   merge_path_element(..., k) for every k in [0, |A| + |B|).
 */
static std::vector<int> merge_by_diagonals(const std::vector<int>& A, const std::vector<int>& B)
{
    std::vector<int> out(A.size() + B.size());
    for (size_t k = 0; k < out.size(); ++k)
        out[k] = merge_path_element(A.data(), A.size(), B.data(), B.size(), k);
    return out;
}

/// Number of failed cases; main() returns nonzero if any failed.
static int failures = 0;

/**
 * @brief Runs one case: diagonal merge vs std::merge, prints PASS/FAIL, counts failures.
 * @param label  Case name printed in the verdict.
 * @param A      Sorted first input.
 * @param B      Sorted second input.
 */
static void run(const std::string& label, const std::vector<int>& A, const std::vector<int>& B)
{
    if (!check_equal(label.c_str(), merge_by_diagonals(A, B), cpu_merge(A, B))) ++failures;
}

/**
 * @brief Runs the HARN-03 edge-case suite plus a stability check.
 * @return 0 if every case passes, 1 otherwise.
 */
int main()
{
    const unsigned seed = 12345;
    std::mt19937 rng(seed);
    std::printf("seed %u\n", seed);

    std::vector<int> empty;
    std::vector<int> five = {1, 3, 5, 7, 9};
    std::vector<int> high = {10, 11, 12};

    run("|A|=0", empty, five);
    run("|B|=0", five, empty);
    run("both empty", empty, empty);
    run("all A < all B", five, high);
    run("all A > all B", high, five);
    run("all keys equal", std::vector<int>(37, 4), std::vector<int>(29, 4));

    // Sizes from HARN-03, total |A|+|B| = n, with even and uneven splits,
    // using keys 0..3 (many ties) and wide keys.
    const size_t sizes[] = {1, 31, 32, 33, 511, 512, 1023, 1024};
    for (size_t n : sizes) {
        for (size_t nA : {size_t(0), n / 2, n / 7, n - 1, n}) {
            if (nA > n) continue;
            for (int maxKey : {3, 1000000}) {
                auto A = random_sorted(nA, maxKey, rng);
                auto B = random_sorted(n - nA, maxKey, rng);
                run("n=" + std::to_string(n) + " nA=" + std::to_string(nA) +
                        " keys<=" + std::to_string(maxKey), A, B);
            }
        }
    }

    // Stability check: tag each key with its source so a wrong tie rule is visible
    // even when keys compare equal. Encode (key, source, index) in one int.
    {
        std::vector<int> A, B;
        for (int i = 0; i < 50; ++i) A.push_back((i / 10) * 100000 + i);          // keys 0..4, A tags < 50
        for (int i = 0; i < 50; ++i) B.push_back((i / 10) * 100000 + 50000 + i);  // same keys, B tags
        // Compare on key only (value / 100000) by merging the keys, then check order of tags.
        std::vector<int> keysA, keysB;
        for (int x : A) keysA.push_back(x / 100000);
        for (int x : B) keysB.push_back(x / 100000);
        std::vector<int> out;
        for (size_t k = 0; k < keysA.size() + keysB.size(); ++k) {
            size_t a = diag_search(keysA.data(), keysA.size(), keysB.data(), keysB.size(), k);
            size_t b = k - a;
            bool takeA = (b >= keysB.size()) || (a < keysA.size() && keysA[a] <= keysB[b]);
            out.push_back(takeA ? A[a] : B[b]);
        }
        std::vector<int> want(A.size() + B.size());
        std::merge(A.begin(), A.end(), B.begin(), B.end(), want.begin(),
                   [](int x, int y) { return x / 100000 < y / 100000; });
        if (!check_equal("stability (A wins ties)", out, want)) ++failures;
    }

    std::printf(failures ? "%d FAILURE(S)\n" : "ALL PASS\n", failures);
    return failures ? 1 : 0;
}
