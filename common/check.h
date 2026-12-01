// check.h — exact comparison against a CPU oracle (HARN-02).
#pragma once

#include <cstdio>
#include <vector>

// Prints PASS, or FAIL with the first mismatching index, and returns the result.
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
