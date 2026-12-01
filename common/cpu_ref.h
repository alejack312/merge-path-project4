/**
 * @file cpu_ref.h
 * @brief CPU oracles every kernel's output is compared against.
 *
 * std::merge is stable and takes A first on ties, matching merge_path.cuh.
 */
#pragma once

#include <algorithm>
#include <vector>

/**
 * @brief Reference merge for Q1, Q2a and Q3.
 * @tparam T  Key type.
 * @param A   Sorted first input.
 * @param B   Sorted second input.
 * @return    The stable merge of A and B (A first on equal keys), size |A| + |B|.
 */
template <typename T>
std::vector<T> cpu_merge(const std::vector<T>& A, const std::vector<T>& B)
{
    std::vector<T> out(A.size() + B.size());
    std::merge(A.begin(), A.end(), B.begin(), B.end(), out.begin());
    return out;
}

/**
 * @brief Reference batch sort for Q2b: sorts each block of d consecutive elements independently.
 * @tparam T  Key type.
 * @param M   Concatenation of the arrays M_0, M_1, ... (taken by value, sorted in place).
 * @param d   Size of each array; a shorter final block is sorted too.
 * @return    M with every d-element block sorted ascending.
 */
template <typename T>
std::vector<T> cpu_sort_batch(std::vector<T> M, size_t d)
{
    for (size_t start = 0; start < M.size(); start += d) {
        size_t end = std::min(start + d, M.size());
        std::sort(M.begin() + start, M.begin() + end);
    }
    return M;
}
