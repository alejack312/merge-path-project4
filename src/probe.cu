/**
 * @file probe.cu
 * @brief ENV-01 smoke test: proves the GPU host can build and run our toolchain.
 *
 * Checks, in order:
 *   1. the device query line (GPU name, compute capability, memory);
 *   2. a trivial kernel: launch, copy back, compare with the expected values;
 *   3. CUDA-event timing through time_kernel_ms() from common/cuda_utils.h;
 *   4. thrust::merge compiles and gives the right answer (Q1/Q3 baseline);
 *   5. cub::DeviceSegmentedSort exists in this toolkit (Q2b baseline). Only
 *      its temp-storage size query is called: that proves the header and the
 *      symbol without needing real data.
 *
 * Build: make SM=XX probe   (see Makefile). Run: ./probe. Expect "PASS".
 */
#include <cstdio>
#include <vector>

#include "cuda_utils.h"  // CUDA_CHECK, time_kernel_ms, print_device_info (-Icommon)

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/merge.h>
#include <cub/cub.cuh>

/// Thread i writes its own index: the simplest kernel whose output is checkable.
__global__ void helloKernel(int *out)
{
    out[threadIdx.x] = threadIdx.x;
}

int main()
{
    // (1) Device line: record it in the README and in every results CSV.
    print_device_info();

    // (2) Hello kernel: 1 block of 128 threads, copy back, verify out[i] == i.
    const int n = 128;
    int *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(int)));
    helloKernel<<<1, n>>>(d_out);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int> h_out(n, -1);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, n * sizeof(int), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
        if (h_out[i] != i) {
            std::printf("FAIL: helloKernel out[%d]=%d, expected %d\n", i, h_out[i], i);
            return 1;
        }
    }

    // (3) Event timing of the same launch: median of 10 timed runs.
    float ms = time_kernel_ms([&] { helloKernel<<<1, n>>>(d_out); }, 10);
    std::printf("median ms: %f\n", ms);
    CUDA_CHECK(cudaFree(d_out));

    // (4) thrust::merge of two tiny sorted arrays must give 1..6.
    thrust::device_vector<int> a(3), b(3), c(6);
    a[0] = 1; a[1] = 3; a[2] = 5;
    b[0] = 2; b[1] = 4; b[2] = 6;
    thrust::merge(a.begin(), a.end(), b.begin(), b.end(), c.begin());
    thrust::host_vector<int> hc = c;
    for (int i = 0; i < 6; ++i) {
        if (hc[i] != i + 1) {
            std::printf("FAIL: thrust::merge result[%d]=%d, expected %d\n", i, hc[i], i + 1);
            return 1;
        }
    }

    // (5) CUB segmented sort: size query only (d_temp_storage == nullptr), so the
    //     dummy pointers are never dereferenced. Success means the symbol exists.
    //     If this fails to compile, record it in Plan 02: the Q2b baseline then
    //     falls back to cub::DeviceMergeSort.
    size_t temp_storage_bytes = 0;
    int *d_keys_in = nullptr, *d_keys_out = nullptr;
    int *d_begin = nullptr, *d_end = nullptr;
    CUDA_CHECK(cub::DeviceSegmentedSort::SortKeys(nullptr, temp_storage_bytes,
                                                  d_keys_in, d_keys_out,
                                                  /*num_items=*/8, /*num_segments=*/2,
                                                  d_begin, d_end));
    std::printf("DeviceSegmentedSort temp_storage_bytes: %zu\n", temp_storage_bytes);

    std::printf("PASS\n");
    return 0;
}
