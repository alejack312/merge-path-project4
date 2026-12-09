/**
 * @file part1_merge_small.cu
 * @brief Project 4, Part 1: single-block Merge Path (|A| + |B| <= 1024).
 *
 * Implements mergeSmall_k using one CUDA block:
 *   1. Coalesced cooperative copy of A and B from global -> shared memory.
 *   2. Per-thread binary search along anti-diagonal `tidx` in shared memory,
 *      keeping search bounds (low, high, mid, a_idx, b_idx) in registers.
 *   3. Coalesced write of M[tidx] back to global memory.
 *
 * Main functions: mergeSmall_k (kernel), runPdfExample, runTestCase, main.
 * The test harness checks every result against std::merge on the host.
 *
 * Dependencies: common.cuh (testCUDA, printDeviceSpecs, mergePathDiagonal), timer.h
 * (course file, not edited), the C++ standard library, and the CUDA runtime.
 * main() is compiled out when P4_NO_MAIN is defined (check_and_time.cu includes this
 * file for its kernels only).
 *
 * Build/run: `make ARCH=sm_89`, then run the part 1 executable (no arguments). Exit code
 * is 0 when all tests pass and 1 otherwise.
 *
 * @author Koshik Seeburrun, Alejandro Jackson
 */

#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <vector>
#include <random>
#include "common.cuh"
#include "timer.h"

/**
 * @brief Part 1 kernel: single-block Merge Path merge of A and B (|A| + |B| <= 1024).
 *
 * Thread tidx loads one element into shared memory, then finds the Merge Path
 * intersection on anti-diagonal tidx and writes output element M[tidx]. Loads and the
 * final write are coalesced (consecutive threads touch adjacent addresses). Search
 * bounds and indices live in per-thread registers.
 *
 * @tparam T Key type, comparable with <= and > (int or float in this project).
 *
 * @param A    Sorted input array in global memory, lenA keys (in, read-only).
 * @param lenA Length of A, in [0, 1024] (in).
 * @param B    Sorted input array in global memory, lenB keys (in, read-only).
 * @param lenB Length of B, in [0, 1024] with lenA + lenB <= 1024 (in).
 * @param M    Merged output in global memory, lenA + lenB keys (out).
 *
 * @pre Launch with 1 block and threadsPerBlock = warp-aligned ceil32(lenA + lenB)
 *      (a multiple of 32, at most 1024), and dynamic shared memory =
 *      (lenA + lenB) * sizeof(T) bytes. Threads with tidx >= lenA + lenB only join the
 *      barrier. A and B must be sorted ascending.
 * @note Writes M[0 .. lenA + lenB - 1] in global memory. On ties, the key from A comes first.
 * @warning The __syncthreads() stays outside every thread-divergent guard so that
 *          the idle tail threads cannot deadlock the block.
 */
template <typename T>
__global__ void mergeSmall_k(
    const T* __restrict__ A, int lenA,
    const T* __restrict__ B, int lenB,
    T* __restrict__ M)
{
    // Dynamic shared memory avoids templated extern __shared__ symbol clashes
    extern __shared__ unsigned char smem[];
    T* sA = reinterpret_cast<T*>(smem);
    T* sB = sA + lenA;

    // Register-resident indices (private to each thread, lifetime of the kernel)
    const int tidx = threadIdx.x;
    const int d    = lenA + lenB;

    // Step 1: Coalesced global -> shared load (consecutive threads read adjacent addresses)
    if (tidx < lenA) {
        sA[tidx] = A[tidx];
    } else if (tidx < d) {
        sB[tidx - lenA] = B[tidx - lenA];
    }

    // Barrier MUST remain outside any thread-divergent guard to prevent deadlock
    __syncthreads();

    // Step 2: Independent diagonal binary search in fast on-chip shared memory
    if (tidx < d) {
        int a_idx, b_idx;
        mergePathDiagonal(sA, lenA, sB, lenB, tidx, a_idx, b_idx);

        // Select winning value in a register, then perform one coalesced global write
        T val;
        if (a_idx < lenA && (b_idx == lenB || sA[a_idx] <= sB[b_idx])) {
            val = sA[a_idx];
        } else {
            val = sB[b_idx];
        }
        M[tidx] = val;
    }
}

/**
 * @brief Explicit verification of the worked example from the project PDF (page 7).
 *
 * Merges A = {1,2,5,6,6,9,11,15,16} (9 keys) and B = {4,7,8,10,12,13,14} (7 keys) with
 * mergeSmall_k<int> and compares the result with std::merge.
 *
 * @return true if the GPU output equals the std::merge reference, false otherwise.
 *
 * @note Allocates and frees device buffers, launches one block of 32 threads (d = 16
 *       rounded up to a warp), and prints a PASS/FAIL line and the merged array to stdout.
 *       Calls exit(EXIT_FAILURE) via testCUDA on any CUDA error.
 */
bool runPdfExample() {
    std::vector<int> hA = {1, 2, 5, 6, 6, 9, 11, 15, 16};
    std::vector<int> hB = {4, 7, 8, 10, 12, 13, 14};
    const int lenA = (int)hA.size();
    const int lenB = (int)hB.size();
    const int d    = lenA + lenB;

    std::vector<int> hM(d), hRef(d);
    std::merge(hA.begin(), hA.end(), hB.begin(), hB.end(), hRef.begin());

    int *dA, *dB, *dM;
    testCUDA(cudaMalloc(&dA, lenA * sizeof(int)));
    testCUDA(cudaMalloc(&dB, lenB * sizeof(int)));
    testCUDA(cudaMalloc(&dM, d    * sizeof(int)));

    testCUDA(cudaMemcpy(dA, hA.data(), lenA * sizeof(int), cudaMemcpyHostToDevice));
    testCUDA(cudaMemcpy(dB, hB.data(), lenB * sizeof(int), cudaMemcpyHostToDevice));

    // Round up to 1 full warp (32 threads)
    int threadsPerBlock = ((d + 31) / 32) * 32;
    mergeSmall_k<int><<<1, threadsPerBlock, d * sizeof(int)>>>(dA, lenA, dB, lenB, dM);
    testCUDA(cudaGetLastError());
    testCUDA(cudaDeviceSynchronize());

    testCUDA(cudaMemcpy(hM.data(), dM, d * sizeof(int), cudaMemcpyDeviceToHost));

    bool ok = (hM == hRef);
    printf("  [%s] PDF Exact Example (|A|=%d, |B|=%d, TPB=%d)\n", ok ? "PASS" : "FAIL", lenA, lenB, threadsPerBlock);
    printf("         Merged M = [");
    for (int i = 0; i < d; ++i) printf("%d%s", hM[i], (i + 1 < d) ? ", " : "]\n");

    testCUDA(cudaFree(dA));
    testCUDA(cudaFree(dB));
    testCUDA(cudaFree(dM));
    return ok;
}

/**
 * @brief Randomized edge-case verification of mergeSmall_k, with optional GPU event timing.
 *
 * Builds two sorted random arrays on the host (fixed seed derived from lenA and lenB),
 * merges them on the GPU, and compares with std::merge. Empty arrays are padded to one
 * element in the allocations so cudaMalloc never receives a size of 0.
 *
 * @tparam T Key type (int or float). For float, keys are the random integer divided by 3.
 *
 * @param label          Name printed in the PASS/FAIL line (in).
 * @param lenA           Length of A, in [0, 1024] (in).
 * @param lenB           Length of B, in [0, 1024] with lenA + lenB <= 1024 (in).
 * @param withDuplicates true draws keys from [0, 15] to force many equal keys; false draws
 *                       from [0, 100000] (in).
 * @param timeIt         true also times 1000 launches with cudaEvent_t and prints the
 *                       average per launch in ms and us (in, default false).
 * @return true if the GPU output equals the std::merge reference, false otherwise.
 *
 * @note Allocates and frees device buffers, runs one warm-up launch before timing, and
 *       prints one line to stdout. Calls exit(EXIT_FAILURE) via testCUDA on a CUDA error.
 */
template <typename T>
bool runTestCase(const char* label, int lenA, int lenB, bool withDuplicates, bool timeIt = false) {
    const int d = lenA + lenB;
    std::vector<T> hA(lenA), hB(lenB), hM(d), hRef(d);

    std::mt19937 rng(42 + lenA * 17 + lenB);
    if (withDuplicates) {
        std::uniform_int_distribution<int> dist(0, 15);
        for (int i = 0; i < lenA; ++i) hA[i] = static_cast<T>(dist(rng));
        for (int i = 0; i < lenB; ++i) hB[i] = static_cast<T>(dist(rng));
    } else {
        std::uniform_int_distribution<int> dist(0, 100000);
        for (int i = 0; i < lenA; ++i) hA[i] = static_cast<T>(dist(rng)) / static_cast<T>(3);
        for (int i = 0; i < lenB; ++i) hB[i] = static_cast<T>(dist(rng)) / static_cast<T>(3);
    }
    std::sort(hA.begin(), hA.end());
    std::sort(hB.begin(), hB.end());
    std::merge(hA.begin(), hA.end(), hB.begin(), hB.end(), hRef.begin());

    T *dA, *dB, *dM;
    testCUDA(cudaMalloc(&dA, std::max(1, lenA) * sizeof(T)));
    testCUDA(cudaMalloc(&dB, std::max(1, lenB) * sizeof(T)));
    testCUDA(cudaMalloc(&dM, std::max(1, d)    * sizeof(T)));

    if (lenA > 0) testCUDA(cudaMemcpy(dA, hA.data(), lenA * sizeof(T), cudaMemcpyHostToDevice));
    if (lenB > 0) testCUDA(cudaMemcpy(dB, hB.data(), lenB * sizeof(T), cudaMemcpyHostToDevice));

    // Warp-aligned block size (multiple of 32, <= 1024)
    int threadsPerBlock = ((d + 31) / 32) * 32;
    if (threadsPerBlock == 0) threadsPerBlock = 32;
    size_t sharedBytes = (size_t)d * sizeof(T);

    // Warmup & correctness run
    mergeSmall_k<T><<<1, threadsPerBlock, sharedBytes>>>(dA, lenA, dB, lenB, dM);
    testCUDA(cudaGetLastError());
    testCUDA(cudaDeviceSynchronize());

    float avgMs = 0.0f;
    if (timeIt) {
        const int ITERS = 1000;
        cudaEvent_t start, stop;
        testCUDA(cudaEventCreate(&start));
        testCUDA(cudaEventCreate(&stop));

        testCUDA(cudaEventRecord(start, 0));
        for (int it = 0; it < ITERS; ++it) {
            mergeSmall_k<T><<<1, threadsPerBlock, sharedBytes>>>(dA, lenA, dB, lenB, dM);
        }
        testCUDA(cudaEventRecord(stop, 0));
        testCUDA(cudaEventSynchronize(stop));

        float totalMs = 0.0f;
        testCUDA(cudaEventElapsedTime(&totalMs, start, stop));
        avgMs = totalMs / ITERS;

        testCUDA(cudaEventDestroy(start));
        testCUDA(cudaEventDestroy(stop));
    }

    if (d > 0) testCUDA(cudaMemcpy(hM.data(), dM, d * sizeof(T), cudaMemcpyDeviceToHost));

    bool ok = (hM == hRef);
    if (ok) {
        if (timeIt) {
            printf("  [PASS] %-28s (|A|=%4d, |B|=%4d, TPB=%4d) | GPU: %.4f ms (%.2f us)\n",
                   label, lenA, lenB, threadsPerBlock, avgMs, avgMs * 1000.0f);
        } else {
            printf("  [PASS] %-28s (|A|=%4d, |B|=%4d, TPB=%4d)\n",
                   label, lenA, lenB, threadsPerBlock);
        }
    } else {
        printf("  [FAIL] %s\n", label);
    }

    testCUDA(cudaFree(dA));
    testCUDA(cudaFree(dB));
    testCUDA(cudaFree(dM));
    return ok;
}

#ifndef P4_NO_MAIN  // check_and_time.cu includes this file for its kernels only
/**
 * @brief Part 1 test driver: runs the PDF example and the edge-case suite for int and float.
 *
 * Cases cover equal sizes, skewed sizes, heavy duplicates, empty A, empty B, and 1 + 1.
 *
 * @return 0 if every test passed, 1 if any failed.
 *
 * @note Prints the device specs and one line per test to stdout.
 */
int main() {
    printDeviceSpecs();

    printf("--- Part 1: Single-Block mergeSmall_k<int> ---\n");
    bool allOk = true;
    allOk &= runPdfExample();
    allOk &= runTestCase<int>("Equal Medium (256 + 256)",    256,  256, false, true);
    allOk &= runTestCase<int>("Max Size (512 + 512)",        512,  512, false, true);
    allOk &= runTestCase<int>("Skewed A << B (13 + 1000)",    13, 1000, false);
    allOk &= runTestCase<int>("Skewed A >> B (999 + 25)",    999,   25, false);
    allOk &= runTestCase<int>("Heavy Duplicates (400 + 624)",400,  624, true);
    allOk &= runTestCase<int>("Empty A (0 + 512)",             0,  512, false);
    allOk &= runTestCase<int>("Empty B (512 + 0)",           512,    0, false);
    allOk &= runTestCase<int>("Tiny Odd (1 + 1)",              1,    1, false);

    printf("\n--- Part 1: Single-Block mergeSmall_k<float> ---\n");
    allOk &= runTestCase<float>("Float Max (512 + 512)",     512,  512, false, true);
    allOk &= runTestCase<float>("Float Skewed (100 + 924)",  100,  924, true);

    printf("\nPart 1 Status: %s\n", allOk ? "ALL TESTS PASSED" : "FAILURES DETECTED");
    return allOk ? 0 : 1;
}
#endif  // P4_NO_MAIN
