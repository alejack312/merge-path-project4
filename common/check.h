/**
 * @file check.h
 * @brief Exact comparison of a kernel's output against a CPU oracle (HARN-02).
 */
#pragma once

#include <cstdio>
#include <vector>

/**
 * @brief Compares two vectors element by element and prints the verdict.
 *
 * Prints "PASS <label>", or "FAIL <label>" with the size mismatch or the first
 * mismatching index and both values.
 *
 * @tparam T     Element type; must support == and conversion to long long.
 * @param label  Name of the test case, printed in the verdict.
 * @param got    Output produced by the kernel (copied back to the host).
 * @param want   Expected output from the CPU oracle.
 * @return       true if the vectors are identical.
 */
template <typename T>
bool check_equal(const char* label, const std::vector<T>& got, const std::vector<T>& want)
{
    if (got.size() != want.size()) {
        std::printf("FAIL %s: size %zu, expected %zu\n", label, got.size(), want.size());
        return false;
    }
    for (size_t i = 0; i < want.size(); ++i) {
        if (!(got[i] == want[i])) {
            std::printf("FAIL %s: first mismatch at index %zu (got %lld, expected %lld)\n",
                        label, i, (long long)got[i], (long long)want[i]);
            return false;
        }
    }
    std::printf("PASS %s\n", label);
    return true;
}
