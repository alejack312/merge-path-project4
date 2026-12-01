// merge_path.cuh — the single diagonal search shared by every question.
//
// Merge Path (Green, McColl & Bader, ICS 2012; Proj2026.pdf Algorithm 2):
// the k-th output element of merge(A, B) lies on cross-diagonal k of the
// |A| x |B| merge grid. A binary search along that diagonal finds how many of
// the first k outputs come from A, so every thread can locate its output
// independently, with no communication.
//
// Tie rule (project-wide, binding): on equal keys A wins, i.e. the merge is
// stable and matches std::merge. Every kernel and the CPU oracle use this rule;
// mixing < and <= duplicates or drops elements at tile boundaries.
//
// This header is plain C++ when compiled without nvcc, so the search can be
// tested on a CPU (tests/test_merge_path_cpu.cpp).
#pragma once

#include <cstddef>

#ifdef __CUDACC__
#define MP_HD __host__ __device__ __forceinline__
#else
#define MP_HD inline
#endif

// Returns a = number of elements taken from A among the first k outputs of the
// stable merge of A[0..nA) and B[0..nB). Then b = k - a come from B.
// Precondition: 0 <= k <= nA + nB, A and B sorted ascending.
template <typename T>
MP_HD size_t diag_search(const T* A, size_t nA, const T* B, size_t nB, size_t k)
{
    // On diagonal k, a ranges over [max(0, k - nB), min(k, nA)].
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

// Returns output element k of the stable merge (0 <= k < nA + nB).
// One call per thread is the Q1 kernel's whole job.
template <typename T>
MP_HD T merge_path_element(const T* A, size_t nA, const T* B, size_t nB, size_t k)
{
    size_t a = diag_search(A, nA, B, nB, k);
    size_t b = k - a;
    // Next output is A[a] unless A is exhausted or B[b] is strictly smaller.
    bool takeA = (b >= nB) || (a < nA && A[a] <= B[b]);
    return takeA ? A[a] : B[b];
}
