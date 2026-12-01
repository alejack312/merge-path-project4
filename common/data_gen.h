// data_gen.h — seeded random inputs. Log the seed so any failure is reproducible.
#pragma once

#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

// n random ints in [0, maxKey], unsorted. A small maxKey (e.g. 3) forces many
// duplicate keys, which is what exposes tie-rule bugs.
inline std::vector<int> random_ints(size_t n, int maxKey, std::mt19937& rng)
{
    std::uniform_int_distribution<int> dist(0, maxKey);
    std::vector<int> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

inline std::vector<int> random_sorted(size_t n, int maxKey, std::mt19937& rng)
{
    std::vector<int> v = random_ints(n, maxKey, rng);
    std::sort(v.begin(), v.end());
    return v;
}
