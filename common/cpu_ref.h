// cpu_ref.h — CPU oracles every kernel is compared against.
// std::merge is stable and takes A first on ties, matching merge_path.cuh.
#pragma once

#include <algorithm>
#include <vector>

template <typename T>
std::vector<T> cpu_merge(const std::vector<T>& A, const std::vector<T>& B)
{
    std::vector<T> out(A.size() + B.size());
    std::merge(A.begin(), A.end(), B.begin(), B.end(), out.begin());
    return out;
}

// Sorts each consecutive block of d elements independently (oracle for Q2b).
template <typename T>
std::vector<T> cpu_sort_batch(std::vector<T> M, size_t d)
{
    for (size_t start = 0; start < M.size(); start += d) {
        size_t end = std::min(start + d, M.size());
        std::sort(M.begin() + start, M.begin() + end);
    }
    return M;
}
