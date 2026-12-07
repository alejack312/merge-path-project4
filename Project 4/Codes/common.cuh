#ifndef COMMON_CUH
#define COMMON_CUH

#include <stdio.h>
#include <stdlib.h>
#include <chrono>
#include <cuda_runtime.h>

// ---------------------------------------------------------------------------
// CUDA Error-Checking Macro (following L. Abbas-Turki's course convention)
// ---------------------------------------------------------------------------
inline void testCUDAImpl(cudaError_t error, const char* file, int line) {
    if (error != cudaSuccess) {
        fprintf(stderr, "CUDA error in file %s at line %d: %s\n",
                file, line, cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }
}
#define testCUDA(error) (testCUDAImpl((error), __FILE__, __LINE__))

// ---------------------------------------------------------------------------
// Wall-Clock Timer Helper (for end-to-end PCIe + GPU pipelines)
// Note: timer.h uses clock() (CPU process time), ideal for CPU baselines.
// For asynchronous GPU + PCIe pipelines, steady_clock + cudaDeviceSynchronize()
// captures true elapsed wall time even while the CPU thread waits on the GPU.
// ---------------------------------------------------------------------------
using WallClock = std::chrono::steady_clock;

inline double elapsedWallMs(WallClock::time_point t0, WallClock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// ---------------------------------------------------------------------------
// Portable Wrapper for cudaMemPrefetchAsync (supports CUDA 12.x & CUDA 13.x)
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// Hardware Query Utility (justifies block/grid/shared-memory dimensions)
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// Core Device Function: Merge Path Binary Search on Anti-Diagonal `diag`
//
// Given sorted arrays A[0..lenA-1] and B[0..lenB-1], finds the unique grid
// intersection (a_idx, b_idx) on anti-diagonal a_idx + b_idx == diag along the
// monotonic 0/1 Merge Path frontier.
//
// Rectangular clamping:
//   a_idx in [max(0, diag - lenB), min(diag, lenA)]
// Guarantees 0 <= mid < lenA and 1 <= (diag - mid) <= lenB on every iteration,
// handling |A| != |B|, empty arrays, and duplicate values without square padding.
//
// All scalar locals live in per-thread registers (lifetime of the kernel).
// ---------------------------------------------------------------------------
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
