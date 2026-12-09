/**
 * @file common.cuh
 * @brief Shared helpers for Project 4 (Merge Path): CUDA error checking, wall-clock timing,
 *        portable prefetch, device query, and the Merge Path diagonal binary search.
 *
 * Main functions: testCUDAImpl / testCUDA, elapsedWallMs, prefetchPortable,
 * printDeviceSpecs, and the device function mergePathDiagonal (used by every kernel).
 *
 * Dependencies: <stdio.h>, <stdlib.h>, <chrono>, <cuda_runtime.h>. Header-only; it is
 * included by part1_merge_small.cu, part2_batch_merge_sort.cu, part3_merge_big.cu and
 * check_and_time.cu. It has no main() and is not compiled on its own.
 *
 * Build/run: nothing to run here. Build the executables that include it with
 * `make ARCH=sm_89` (nvcc, -arch=sm_XX set to the GPU's compute capability).
 *
 * @author Koshik Seeburrun, Alejandro Jackson
 */

#ifndef COMMON_CUH
#define COMMON_CUH

#include <stdio.h>
#include <stdlib.h>
#include <chrono>
#include <cuda_runtime.h>

/**
 * @brief Checks a CUDA runtime status and aborts the program on failure
 *        (following L. Abbas-Turki's course convention).
 *
 * @param error CUDA status code returned by a runtime call (in).
 * @param file  Source file name of the call site, supplied by testCUDA via __FILE__ (in).
 * @param line  Source line number of the call site, supplied by testCUDA via __LINE__ (in).
 *
 * @note Side effect: on any status other than cudaSuccess it prints the file, line and
 *       cudaGetErrorString message to stderr, then calls exit(EXIT_FAILURE).
 *       Call it through the testCUDA macro so that file and line are filled in.
 */
inline void testCUDAImpl(cudaError_t error, const char* file, int line) {
    if (error != cudaSuccess) {
        fprintf(stderr, "CUDA error in file %s at line %d: %s\n",
                file, line, cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }
}
/**
 * @def testCUDA(error)
 * @brief Wraps testCUDAImpl so the failing call site (__FILE__, __LINE__) is reported.
 * @param error Expression yielding a cudaError_t, for example a cudaMalloc call.
 * @note Calls exit(EXIT_FAILURE) if the status is not cudaSuccess.
 */
#define testCUDA(error) (testCUDAImpl((error), __FILE__, __LINE__))

/**
 * @brief Monotonic clock used for wall-time measurements of end-to-end PCIe + GPU pipelines.
 *
 * timer.h uses clock() (CPU process time), which is ideal for CPU baselines.
 * For asynchronous GPU + PCIe pipelines, steady_clock + cudaDeviceSynchronize()
 * captures true elapsed wall time even while the CPU thread waits on the GPU.
 */
using WallClock = std::chrono::steady_clock;

/**
 * @brief Returns the elapsed wall-clock time between two WallClock time points.
 *
 * @param t0 Start time point, for example from WallClock::now() (in).
 * @param t1 End time point, expected to be >= t0 (in).
 * @return Elapsed time in milliseconds, as a double.
 */
inline double elapsedWallMs(WallClock::time_point t0, WallClock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

/**
 * @brief Portable wrapper for cudaMemPrefetchAsync (supports CUDA 12.x and CUDA 13.x).
 *
 * CUDA 13 takes a cudaMemLocation (device 0 or host); older toolkits take a device
 * ordinal (0) or cudaCpuDeviceId. The CUDART_VERSION check selects the right signature.
 *
 * @param ptr    Start of a Unified Memory (cudaMallocManaged) range (in).
 * @param bytes  Size of the range in bytes (in).
 * @param toGPU  true prefetches to device 0, false prefetches to the host (in).
 * @param stream Stream that orders the prefetch; 0 is the default stream (in).
 * @return The cudaError_t of the prefetch call; the caller should pass it to testCUDA.
 *
 * @note Asynchronous: it only enqueues the migration on `stream`. Always uses device 0.
 */
inline cudaError_t prefetchPortable(const void* ptr, size_t bytes,
                                    bool toGPU, cudaStream_t stream = 0) {
#if CUDART_VERSION >= 13000
    cudaMemLocation loc{};
    loc.type = toGPU ? cudaMemLocationTypeDevice : cudaMemLocationTypeHost;
    loc.id   = 0;
    return cudaMemPrefetchAsync(ptr, bytes, loc, 0, stream);
#else
    return cudaMemPrefetchAsync(ptr, bytes, toGPU ? 0 : cudaCpuDeviceId, stream);
#endif
}

/**
 * @brief Prints the GPU properties that justify the block, grid and shared-memory sizes.
 *
 * Reports name, compute capability, SM count, warp size, threads per block and per SM,
 * shared memory per block and per SM (KB), registers per block, global memory (GB)
 * and whether host memory can be mapped.
 *
 * @param device CUDA device ordinal to query, valid range [0, deviceCount-1] (in).
 *
 * @note Writes to stdout. Calls exit(EXIT_FAILURE) via testCUDA if the query fails.
 */
inline void printDeviceSpecs(int device = 0) {
    cudaDeviceProp prop;
    testCUDA(cudaGetDeviceProperties(&prop, device));
    printf("==================================================\n");
    printf("GPU Name:                  %s\n", prop.name);
    printf("Compute Capability:        %d.%d\n", prop.major, prop.minor);
    printf("Multiprocessors (SMs):     %d\n", prop.multiProcessorCount);
    printf("Warp Size:                 %d\n", prop.warpSize);
    printf("Max Threads / Block:       %d\n", prop.maxThreadsPerBlock);
    printf("Max Threads / SM:          %d\n", prop.maxThreadsPerMultiProcessor);
    printf("Shared Mem / Block:        %zu KB\n", prop.sharedMemPerBlock / 1024);
    printf("Shared Mem / SM:           %zu KB\n", prop.sharedMemPerMultiprocessor / 1024);
    printf("Registers / Block:         %d\n", prop.regsPerBlock);
    printf("Global Memory:             %.2f GB\n",
           prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    printf("Can Map Host Memory:       %s\n", prop.canMapHostMemory ? "Yes" : "No");
    printf("==================================================\n\n");
}

/**
 * @brief Core device function: Merge Path binary search on anti-diagonal `diag`.
 *
 * Given sorted arrays A[0..lenA-1] and B[0..lenB-1], finds the unique grid
 * intersection (a_idx, b_idx) on anti-diagonal a_idx + b_idx == diag along the
 * monotonic 0/1 Merge Path frontier.
 *
 * Rectangular clamping:
 *   a_idx in [max(0, diag - lenB), min(diag, lenA)]
 * Guarantees 0 <= mid < lenA and 1 <= (diag - mid) <= lenB on every iteration,
 * handling |A| != |B|, empty arrays, and duplicate values without square padding.
 *
 * All scalar locals live in per-thread registers (lifetime of the kernel).
 *
 * @tparam T Key type; needs operator> (for example int or float).
 *
 * @param A     Sorted input array, in global or shared memory (in, read-only).
 * @param lenA  Length of A, >= 0 (in).
 * @param B     Sorted input array, in global or shared memory (in, read-only).
 * @param lenB  Length of B, >= 0 (in).
 * @param diag  Anti-diagonal index, valid range [0, lenA + lenB] (in). A thread that merges
 *              output slot k passes diag = k.
 * @param a_idx Number of elements of A that precede output position diag (out).
 * @param b_idx Number of elements of B that precede output position diag, = diag - a_idx (out).
 *
 * @note No side effects: reads A and B only, writes only the two reference outputs.
 *       Each thread runs its own search, so it is safe to call from any number of threads.
 * @note Ties: the comparison A[mid] > B[...] sends equal keys to A first, so A wins ties.
 */
template <typename T>
__device__ __forceinline__ void mergePathDiagonal(
    const T* __restrict__ A, int lenA,
    const T* __restrict__ B, int lenB,
    int diag,
    int& a_idx, int& b_idx)
{
    int low  = (diag > lenB) ? (diag - lenB) : 0;
    int high = (diag < lenA) ? diag : lenA;

    while (low < high) {
        int mid   = low + ((high - low) >> 1); // Overflow-safe midpoint
        int b_pos = diag - mid;                // Guaranteed in [1, lenB]
        if (A[mid] > B[b_pos - 1]) {
            high = mid;                        // In '0' region: move up-right
        } else {
            low = mid + 1;                     // In '1' region: move down-left
        }
    }

    a_idx = low;
    b_idx = diag - low;
}

#endif // COMMON_CUH
