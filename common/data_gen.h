/**
 * @file data_gen.h
 * @brief Seeded random inputs. Log the seed so any failure is reproducible.
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

/**
 * @brief Generates n uniformly random ints, unsorted.
 * @param n       Number of values.
 * @param maxKey  Largest key; values lie in [0, maxKey]. A small maxKey (e.g. 3)
 *                forces many duplicate keys, which exposes tie-rule bugs.
 * @param rng     Seeded generator, advanced by n draws.
 * @return        The n values.
 */
inline std::vector<int> random_ints(size_t n, int maxKey, std::mt19937& rng)
{
    std::uniform_int_distribution<int> dist(0, maxKey);
    std::vector<int> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

/**
 * @brief Generates n random ints in [0, maxKey], sorted ascending (a valid merge input).
 * @param n       Number of values.
 * @param maxKey  Largest key (see random_ints).
 * @param rng     Seeded generator.
 * @return        The n values, sorted.
 */
inline std::vector<int> random_sorted(size_t n, int maxKey, std::mt19937& rng)
{
    std::vector<int> v = random_ints(n, maxKey, rng);
    std::sort(v.begin(), v.end());
    return v;
}
