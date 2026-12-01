// cuda_utils.h — error checking and kernel timing (nvcc only).
//
// Timing uses CUDA events, not the course timer.h: timer.h calls clock(),
// which measures host CPU time, not GPU kernel time (HARN-04).
#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call,         \
                         __FILE__, __LINE__, cudaGetErrorString(err_));         \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (0)

// Call right after a kernel launch: catches launch-configuration errors.
#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())

// Runs launch() once to warm up, then `reps` timed times; returns the median in ms.
// launch must only enqueue kernels: host<->device copies stay outside the timing.
template <typename Launch>
float time_kernel_ms(Launch launch, int reps = 20)
{
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    launch();  // warm-up
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> times(reps);
    for (int r = 0; r < reps; ++r) {
        CUDA_CHECK(cudaEventRecord(start));
        launch();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK_LAUNCH();
        CUDA_CHECK(cudaEventElapsedTime(&times[r], start, stop));
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    std::nth_element(times.begin(), times.begin() + reps / 2, times.end());
    return times[reps / 2];
}

// Prints the device name and compute capability; record these in the README and CSV.
inline void print_device_info()
{
    int dev = 0;
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    std::printf("GPU: %s (sm_%d%d), %.1f GB\n", p.name, p.major, p.minor,
                p.totalGlobalMem / 1e9);
}
