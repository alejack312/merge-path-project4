/**
 * @file merge_path.cuh
 * @brief The single diagonal search shared by every question (Q1, Q2a, Q2b, Q3).
 *
 * Merge Path (Green, McColl & Bader, ICS 2012; Proj2026.pdf Algorithm 2):
 * the k-th output element of merge(A, B) lies on cross-diagonal k of the
 * |A| x |B| merge grid. A binary search along that diagonal finds how many of
 * the first k outputs come from A, so every thread can locate its output
 * independently, with no communication.
 *
 * The search is iterative (a while loop), not recursive: GPU threads have a
 * tiny stack, and a loop of at most log2(min(|A|, |B|)) + 1 steps is cheaper.
 *
 * Tie rule (project-wide, binding): on equal keys A wins, i.e. the merge is
 * stable and matches std::merge. Every kernel and the CPU oracle use this rule;
 * mixing < and <= duplicates or drops elements at tile boundaries.
 *
 * Compiled without nvcc this header is plain C++, so the search can be tested
 * on a CPU (tests/test_merge_path_cpu.cpp).
 */
#pragma once

#include <cstddef>

/// Marks a function callable from both host and device under nvcc; plain inline under g++.
#ifdef __CUDACC__
#define MP_HD __host__ __device__ __forceinline__
#else
#define MP_HD inline
#endif

/**
 * @brief Finds how many of the first k merged outputs come from A.
 *
 * Binary search along cross-diagonal k of the merge grid. On diagonal k the
 * A-count lies in [max(0, k - nB), min(k, nA)]; each probe i (with j = k - i
 * from B) asks whether A[i] precedes B[j - 1] in the stable merge.
 *
 * @tparam T  Key type; must support operator<=.
 * @param A   Sorted (ascending) first input.
 * @param nA  Number of elements in A.
 * @param B   Sorted (ascending) second input.
 * @param nB  Number of elements in B.
 * @param k   Diagonal index, 0 <= k <= nA + nB.
 * @return    a, the number of elements of A among the first k outputs;
 *            the remaining b = k - a come from B.
 *
 * @note Reads only A[lo..hi) and B[k-hi .. k-lo), all in bounds (see loop comment).
 */
template <typename T>
MP_HD size_t diag_search(const T* A, size_t nA, const T* B, size_t nB, size_t k)
{
    size_t lo = (k > nB) ? k - nB : 0;
    size_t hi = (k < nA) ? k : nA;

    // Invariant: the answer is in [lo, hi]. Probe i (A count) and j = k - i.
    // If A[i] <= B[j - 1], A[i] precedes B[j - 1] in the stable merge
    // (A wins ties), so at least i + 1 elements come from A.
    // Bounds: lo <= i < hi <= nA, and 1 <= j <= nB, so both reads are in range.
    while (lo < hi) {
        size_t i = lo + (hi - lo) / 2;
        size_t j = k - i;
        if (A[i] <= B[j - 1]) {
            lo = i + 1;
        } else {
            hi = i;
        }
    }
    return lo;
}

/**
 * @brief Computes output element k of the stable merge of A and B.
 *
 * One call per thread (thread k computes output k) is the whole Q1 kernel body.
 *
 * @tparam T  Key type; must support operator<=.
 * @param A   Sorted (ascending) first input.
 * @param nA  Number of elements in A.
 * @param B   Sorted (ascending) second input.
 * @param nB  Number of elements in B.
 * @param k   Output index, 0 <= k < nA + nB.
 * @return    The k-th element of merge(A, B), taking A first on equal keys.
 */
template <typename T>
MP_HD T merge_path_element(const T* A, size_t nA, const T* B, size_t nB, size_t k)
{
    size_t a = diag_search(A, nA, B, nB, k);
    size_t b = k - a;
    // Next output is A[a] unless A is exhausted or B[b] is strictly smaller.
    bool takeA = (b >= nB) || (a < nA && A[a] <= B[b]);
    return takeA ? A[a] : B[b];
}
