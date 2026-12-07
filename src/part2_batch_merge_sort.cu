/******************************************************************************
 * Project 4 — Part 2: Batched Small Merge & Batched Small Sort (d <= 1024)
 *
 * Includes:
 *   - Part 2a: mergeSmallBatch_k  (multi-pair per block via Qt / tidx / gbx)
 *   - Part 2b: sortSmallBatch_k   (single-kernel on-chip ping-pong merge sort)
 *   - Part 2 End-to-End Pipeline: Pageable vs. Pinned (cudaHostAlloc) vs.
 *     4-Stream Breadth-First Async Overlap vs. Unified vs. Mapped Zero-Copy
 ******************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <vector>
#include <random>
#include "common.cuh"
#include "timer.h"

// ---------------------------------------------------------------------------
// Helper: Choose threadsPerBlock as a multiple of d <= 1024, tuned for L4.
// L4 supports 1536 threads/SM: capping at 512 for d <= 512 allows 3 blocks/SM
// (100% occupancy), whereas TPB = 1024 fits only 1 block/SM (66.7% occupancy).
// ---------------------------------------------------------------------------
int chooseBatchBlockSize(int d) {
    int target = (d <= 512) ? 512 : 1024;
    int pairsPerBlock = target / d;
    if (pairsPerBlock < 1) pairsPerBlock = 1;
    return pairsPerBlock * d;
}

// ---------------------------------------------------------------------------
// Part 2a Kernel: Batched Merge of N pairs (A_i, B_i) with |A_i| + |B_i| = d <= 1024
// Launch: mergeSmallBatch_k<<<numBlocks, threadsPerBlock, smemBytes>>>(...)
// where threadsPerBlock is a multiple of d (<= 1024).
// Input contract: every pair in the batch has the same split, |A_i| = lenA and
// |B_i| = lenB for all i. A is laid out as N blocks of lenA keys and B as N
// blocks of lenB keys. Batches whose pairs split d differently are not supported.
// The grid must cover all pairs: numBlocks >= ceil(N / (threadsPerBlock / d)).
// ---------------------------------------------------------------------------
template <typename T>
__global__ void mergeSmallBatch_k(
    const T* __restrict__ A, int lenA,
    const T* __restrict__ B, int lenB,
    T* __restrict__ M,
    int d, int N)
{
    // Dynamic shared memory holds all (blockDim.x / d) pairs handled by this block
    extern __shared__ unsigned char smem[];
    T* sMem = reinterpret_cast<T*>(smem);

    // Core batched indices (register-resident, lifetime of the kernel)
    const int Qt   = threadIdx.x / d;                    // Local pair ID inside block
    const int tidx = threadIdx.x - (Qt * d);             // Local diagonal ID in [0, d-1]
    const int gbx  = Qt + blockIdx.x * (blockDim.x / d); // Global pair ID in [0, N-1]

    // Shared slice owned by local pair Qt
    T* sA = sMem + Qt * d;
    T* sB = sA + lenA;

    // Step 1: Load A_gbx and B_gbx from global memory into shared memory
    if (gbx < N) {
        if (tidx < lenA) {
            sA[tidx] = A[(size_t)gbx * lenA + tidx];
        } else {
            sB[tidx - lenA] = B[(size_t)gbx * lenB + (tidx - lenA)];
        }
    }

    // Barrier MUST remain outside `if (gbx < N)` so tail blocks never deadlock
    __syncthreads();

    // Step 2: Merge Path binary search in shared memory + coalesced global write
    // Algebraically: gbx * d + tidx == blockIdx.x * blockDim.x + threadIdx.x
    if (gbx < N) {
        int a_idx, b_idx;
        mergePathDiagonal(sA, lenA, sB, lenB, tidx, a_idx, b_idx);

        T val;
        if (a_idx < lenA && (b_idx == lenB || sA[a_idx] <= sB[b_idx])) {
            val = sA[a_idx];
        } else {
            val = sB[b_idx];
        }
        M[(size_t)gbx * d + tidx] = val;
    }
}

// ---------------------------------------------------------------------------
// Part 2b Kernel: Batched Bottom-Up Merge Sort of N arrays M_i of size d <= 1024
// Executes all ceil(log2(d)) passes on-chip in double-buffered shared memory
// (1 coalesced global read + 1 coalesced global write). Supports arbitrary d <= 1024.
// ---------------------------------------------------------------------------
template <typename T>
__global__ void sortSmallBatch_k(
    const T* __restrict__ M_in,
    T* __restrict__ M_out,
    int d, int N)
{
    // Double buffer in shared memory: 2 * blockDim.x elements (4 KB at TPB=512)
    extern __shared__ unsigned char smem[];
    T* s_src = reinterpret_cast<T*>(smem);
    T* s_dst = s_src + blockDim.x;

    // Core batched indices (stored in registers)
    const int Qt   = threadIdx.x / d;
    const int tidx = threadIdx.x - (Qt * d);
    const int gbx  = Qt + blockIdx.x * (blockDim.x / d);

    // Step 1: Coalesced global load into s_src
    if (gbx < N) {
        s_src[threadIdx.x] = M_in[(size_t)gbx * d + tidx];
    }
    __syncthreads();

    // Step 2: Iterative bottom-up merge passes entirely in shared memory
    for (int width = 1; width < d; width <<= 1) {
        if (gbx < N) {
            const int twoWidth  = width << 1;
            const int startA    = tidx & ~(twoWidth - 1); // Fast power-of-2 floor
            const int lenA      = min(width, d - startA);
            const int startB    = startA + lenA;
            const int lenB      = max(0, min(width, d - startB));
            const int localDiag = tidx - startA;

            const T* myArr = s_src + Qt * d;

            if (lenB == 0) {
                // Unpaired tail when d is not a power of 2: carry forward directly
                s_dst[threadIdx.x] = myArr[tidx];
            } else {
                int a_idx, b_idx;
                mergePathDiagonal(myArr + startA, lenA,
                                  myArr + startB, lenB,
                                  localDiag, a_idx, b_idx);

                T val;
                if (a_idx < lenA && (b_idx == lenB || myArr[startA + a_idx] <= myArr[startB + b_idx])) {
                    val = myArr[startA + a_idx];
                } else {
                    val = myArr[startB + b_idx];
                }
                s_dst[threadIdx.x] = val;
            }
        }

        // Synchronize entire block before swapping ping-pong pointers in registers
        __syncthreads();
        T* tmp = s_src;
        s_src  = s_dst;
        s_dst  = tmp;
    }

    // Step 3: Coalesced global write back from final sorted buffer
    if (gbx < N) {
        M_out[(size_t)gbx * d + tidx] = s_src[threadIdx.x];
    }
}

// ---------------------------------------------------------------------------
// Kernel Benchmark Runner for Part 2a & Part 2b across d <= 1024
// ---------------------------------------------------------------------------
template <typename T>
bool benchmarkPart2Kernels(const char* modeLabel, const char* typeName,
                           const std::vector<int>& dValues, bool fixedTotalElements,
                           int targetParam, FILE* csvFile)
{
    printf("\n========================================================================================================\n");
    printf("PART 2 KERNEL STUDY — MODE: %s | TYPE: %s\n", modeLabel, typeName);
    printf("========================================================================================================\n");
    printf("%5s | %8s | %4s | %6s | %9s | %9s | %7s | %9s | %9s | %7s | %s\n",
           "d", "N", "TPB", "Blocks",
           "Merge(ms)", "MergeGB/s", "M-Spd",
           "Sort(ms)", "SortME/s", "S-Spd", "Check");
    printf("--------------------------------------------------------------------------------------------------------\n");

    const int GPU_ITERS = 200;
    std::mt19937 rng(2026);
    std::uniform_int_distribution<int> dist(0, 1000000);
    bool allPassed = true;

    for (int d : dValues) {
        int N = fixedTotalElements ? (targetParam / d) : targetParam;
        if (N < 1000) N = 1000; // Project statement requires N >= 1e3

        int lenA = d / 2;
        int lenB = d - lenA;
        size_t totalElems = (size_t)N * d;

        std::vector<T> hA((size_t)N * lenA);
        std::vector<T> hB((size_t)N * lenB);
        std::vector<T> hM_gpu(totalElems);
        std::vector<T> hUnsorted(totalElems);
        std::vector<T> hSorted_gpu(totalElems);

        for (size_t idx = 0; idx < totalElems; ++idx) {
            hUnsorted[idx] = static_cast<T>(dist(rng));
        }
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < lenA; ++j) hA[(size_t)i * lenA + j] = hUnsorted[(size_t)i * d + j];
            for (int j = 0; j < lenB; ++j) hB[(size_t)i * lenB + j] = hUnsorted[(size_t)i * d + lenA + j];
            std::sort(hA.begin() + (size_t)i * lenA, hA.begin() + (size_t)(i + 1) * lenA);
            std::sort(hB.begin() + (size_t)i * lenB, hB.begin() + (size_t)(i + 1) * lenB);
        }

        // CPU Reference Baselines (using course timer.h)
        std::vector<T> hM_ref(totalElems);
        Timer cpuMergeTimer;
        cpuMergeTimer.start();
        for (int i = 0; i < N; ++i) {
            std::merge(hA.begin() + (size_t)i * lenA, hA.begin() + (size_t)(i + 1) * lenA,
                       hB.begin() + (size_t)i * lenB, hB.begin() + (size_t)(i + 1) * lenB,
                       hM_ref.begin() + (size_t)i * d);
        }
        cpuMergeTimer.add();
        double cpuMergeMs = cpuMergeTimer.getsum() * 1000.0;

        std::vector<T> hSorted_ref = hUnsorted;
        Timer cpuSortTimer;
        cpuSortTimer.start();
        for (int i = 0; i < N; ++i) {
            std::sort(hSorted_ref.begin() + (size_t)i * d,
                      hSorted_ref.begin() + (size_t)(i + 1) * d);
        }
        cpuSortTimer.add();
        double cpuSortMs = cpuSortTimer.getsum() * 1000.0;

        // Device Allocations
        T *dA, *dB, *dM, *dUnsorted, *dSorted;
        testCUDA(cudaMalloc(&dA,        (size_t)N * lenA * sizeof(T)));
        testCUDA(cudaMalloc(&dB,        (size_t)N * lenB * sizeof(T)));
        testCUDA(cudaMalloc(&dM,        totalElems * sizeof(T)));
        testCUDA(cudaMalloc(&dUnsorted, totalElems * sizeof(T)));
        testCUDA(cudaMalloc(&dSorted,   totalElems * sizeof(T)));

        testCUDA(cudaMemcpy(dA,        hA.data(),        (size_t)N * lenA * sizeof(T), cudaMemcpyHostToDevice));
        testCUDA(cudaMemcpy(dB,        hB.data(),        (size_t)N * lenB * sizeof(T), cudaMemcpyHostToDevice));
        testCUDA(cudaMemcpy(dUnsorted, hUnsorted.data(), totalElems * sizeof(T),       cudaMemcpyHostToDevice));

        int threadsPerBlock = chooseBatchBlockSize(d);
        int pairsPerBlock   = threadsPerBlock / d;
        int numBlocks       = (N + pairsPerBlock - 1) / pairsPerBlock;

        size_t mergeSmemBytes = (size_t)threadsPerBlock * sizeof(T);
        size_t sortSmemBytes  = (size_t)2 * threadsPerBlock * sizeof(T);

        // Warmup launches
        mergeSmallBatch_k<T><<<numBlocks, threadsPerBlock, mergeSmemBytes>>>(dA, lenA, dB, lenB, dM, d, N);
        sortSmallBatch_k<T> <<<numBlocks, threadsPerBlock, sortSmemBytes>>> (dUnsorted, dSorted, d, N);
        testCUDA(cudaGetLastError());
        testCUDA(cudaDeviceSynchronize());

        // GPU Timing via cudaEvent_t
        cudaEvent_t start, stop;
        testCUDA(cudaEventCreate(&start));
        testCUDA(cudaEventCreate(&stop));

        testCUDA(cudaEventRecord(start, 0));
        for (int it = 0; it < GPU_ITERS; ++it) {
            mergeSmallBatch_k<T><<<numBlocks, threadsPerBlock, mergeSmemBytes>>>(dA, lenA, dB, lenB, dM, d, N);
        }
        testCUDA(cudaEventRecord(stop, 0));
        testCUDA(cudaEventSynchronize(stop));
        float mergeTotalMs = 0.0f;
        testCUDA(cudaEventElapsedTime(&mergeTotalMs, start, stop));
        float gpuMergeMs = mergeTotalMs / GPU_ITERS;

        testCUDA(cudaEventRecord(start, 0));
        for (int it = 0; it < GPU_ITERS; ++it) {
            sortSmallBatch_k<T><<<numBlocks, threadsPerBlock, sortSmemBytes>>>(dUnsorted, dSorted, d, N);
        }
        testCUDA(cudaEventRecord(stop, 0));
        testCUDA(cudaEventSynchronize(stop));
        float sortTotalMs = 0.0f;
        testCUDA(cudaEventElapsedTime(&sortTotalMs, start, stop));
        float gpuSortMs = sortTotalMs / GPU_ITERS;

        testCUDA(cudaEventDestroy(start));
        testCUDA(cudaEventDestroy(stop));

        // Exact correctness verification across all N arrays
        testCUDA(cudaMemcpy(hM_gpu.data(),      dM,      totalElems * sizeof(T), cudaMemcpyDeviceToHost));
        testCUDA(cudaMemcpy(hSorted_gpu.data(), dSorted, totalElems * sizeof(T), cudaMemcpyDeviceToHost));

        bool ok = (hM_gpu == hM_ref) && (hSorted_gpu == hSorted_ref);
        allPassed &= ok;

        double mergeGBs   = (2.0 * totalElems * sizeof(T)) / (gpuMergeMs * 1e6);
        double sortMElems = (double)totalElems / (gpuSortMs * 1e3);
        double mergeSpd   = cpuMergeMs / gpuMergeMs;
        double sortSpd    = cpuSortMs  / gpuSortMs;

        printf("%5d | %8d | %4d | %6d | %9.4f | %9.2f | %6.1fx | %9.4f | %9.1f | %6.1fx | %s\n",
               d, N, threadsPerBlock, numBlocks,
               gpuMergeMs, mergeGBs, mergeSpd,
               gpuSortMs, sortMElems, sortSpd,
               ok ? "PASS" : "FAIL");

        if (csvFile) {
            fprintf(csvFile, "%s,%s,%d,%d,%d,%d,%.6f,%.6f,%.2f,%.2f,%.6f,%.6f,%.2f,%.2f\n",
                    modeLabel, typeName, d, N, threadsPerBlock, numBlocks,
                    gpuMergeMs, cpuMergeMs, mergeGBs, mergeSpd,
                    gpuSortMs, cpuSortMs, sortMElems, sortSpd);
        }

        testCUDA(cudaFree(dA));
        testCUDA(cudaFree(dB));
        testCUDA(cudaFree(dM));
        testCUDA(cudaFree(dUnsorted));
        testCUDA(cudaFree(dSorted));
    }
    return allPassed;
}

// ---------------------------------------------------------------------------
// Part 2b End-to-End Pipeline Optimization Study (Host <-> GPU Transfer + Sort)
// Evaluates Pinned Memory, Breadth-First CUDA Streams, Unified Memory, and Mapped Memory
// ---------------------------------------------------------------------------
bool benchmarkPart2Pipeline(FILE* csvFile) {
    const int d = 1024;
    const int N = 32768; // 33.55M floats = 128 MB input + 128 MB output
    const size_t totalElems = (size_t)N * d;
    const size_t totalBytes = totalElems * sizeof(float);
    const size_t smemBytes  = 2 * d * sizeof(float);
    const int ITERS = 10;

    printf("\n==========================================================================================\n");
    printf("PART 2b END-TO-END PIPELINE: sortSmallBatch_k (d=%d, N=%d => 128 MB H2D + 128 MB D2H)\n", d, N);
    printf("==========================================================================================\n");
    printf("%-40s | %10s | %10s | %8s | %s\n",
           "Memory & Concurrency Strategy", "Time (ms)", "Eff. GB/s", "Speedup", "Check");
    printf("------------------------------------------------------------------------------------------\n");

    std::vector<float> masterIn(totalElems);
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(0.0f, 1e6f);
    for (size_t i = 0; i < totalElems; ++i) masterIn[i] = dist(rng);

    auto verifyMatch = [&](const float* arr, const std::vector<float>& ref) {
        return memcmp(arr, ref.data(), totalBytes) == 0;
    };

    bool allPassed = true;

    // 1. Pageable Host Memory + Default Synchronous Stream (Baseline)
    float* hIn_page  = (float*)malloc(totalBytes);
    float* hOut_page = (float*)malloc(totalBytes);
    memcpy(hIn_page, masterIn.data(), totalBytes);

    float *dIn, *dOut;
    testCUDA(cudaMalloc(&dIn,  totalBytes));
    testCUDA(cudaMalloc(&dOut, totalBytes));

    // Warmup & build verified reference
    testCUDA(cudaMemcpy(dIn, hIn_page, totalBytes, cudaMemcpyHostToDevice));
    sortSmallBatch_k<float><<<N, d, smemBytes>>>(dIn, dOut, d, N);
    testCUDA(cudaGetLastError());
    testCUDA(cudaMemcpy(hOut_page, dOut, totalBytes, cudaMemcpyDeviceToHost));
    testCUDA(cudaDeviceSynchronize());
    std::vector<float> hRef(hOut_page, hOut_page + totalElems);

    bool ok_page = true;
    for (int a = 0; a < N && ok_page; ++a) {
        for (int j = 1; j < d; ++j) {
            if (hRef[(size_t)a * d + j] < hRef[(size_t)a * d + j - 1]) { ok_page = false; break; }
        }
    }
    allPassed &= ok_page;

    auto t0 = WallClock::now();
    for (int it = 0; it < ITERS; ++it) {
        testCUDA(cudaMemcpy(dIn, hIn_page, totalBytes, cudaMemcpyHostToDevice));
        sortSmallBatch_k<float><<<N, d, smemBytes>>>(dIn, dOut, d, N);
        testCUDA(cudaMemcpy(hOut_page, dOut, totalBytes, cudaMemcpyDeviceToHost));
    }
    testCUDA(cudaDeviceSynchronize());
    double ms_page = elapsedWallMs(t0, WallClock::now()) / ITERS;
    double baseMs  = ms_page;

    printf("%-40s | %10.3f | %10.2f | %7.2fx | %s\n",
           "1. Pageable + Sync (Default)", ms_page, (2.0 * totalBytes) / (ms_page * 1e6), 1.0, ok_page ? "PASS" : "FAIL");
    fprintf(csvFile, "pageable_sync,%.4f,%.2f,%.2f\n", ms_page, (2.0 * totalBytes) / (ms_page * 1e6), 1.0);

    // 2. Pinned (Locked) Host Memory + Synchronous Stream
    float *hIn_pin, *hOut_pin;
    testCUDA(cudaHostAlloc(&hIn_pin,  totalBytes, cudaHostAllocDefault));
    testCUDA(cudaHostAlloc(&hOut_pin, totalBytes, cudaHostAllocDefault));
    memcpy(hIn_pin, masterIn.data(), totalBytes);

    testCUDA(cudaDeviceSynchronize());
    t0 = WallClock::now();
    for (int it = 0; it < ITERS; ++it) {
        testCUDA(cudaMemcpy(dIn, hIn_pin, totalBytes, cudaMemcpyHostToDevice));
        sortSmallBatch_k<float><<<N, d, smemBytes>>>(dIn, dOut, d, N);
        testCUDA(cudaMemcpy(hOut_pin, dOut, totalBytes, cudaMemcpyDeviceToHost));
    }
    testCUDA(cudaDeviceSynchronize());
    double ms_pin = elapsedWallMs(t0, WallClock::now()) / ITERS;
    bool ok_pin = verifyMatch(hOut_pin, hRef);
    allPassed &= ok_pin;

    printf("%-40s | %10.3f | %10.2f | %7.2fx | %s\n",
           "2. Pinned (Locked) + Sync", ms_pin, (2.0 * totalBytes) / (ms_pin * 1e6), baseMs / ms_pin, ok_pin ? "PASS" : "FAIL");
    fprintf(csvFile, "pinned_sync,%.4f,%.2f,%.2f\n", ms_pin, (2.0 * totalBytes) / (ms_pin * 1e6), baseMs / ms_pin);

    // 3. Pinned + 8 CUDA Streams (Breadth-First Async Overlap: 1 chunk per stream)
    // Strictly follows Lecture 3 breadth-first pattern so each stream has a clean
    // H2D -> Kernel -> D2H sequence with no intra-stream blocking.
    const int NUM_STREAMS   = 8;
    const int chunkN        = N / NUM_STREAMS;
    const size_t chunkElems = (size_t)chunkN * d;
    const size_t chunkBytes = chunkElems * sizeof(float);

    cudaStream_t streams[NUM_STREAMS];
    for (int s = 0; s < NUM_STREAMS; ++s) testCUDA(cudaStreamCreate(&streams[s]));

    // Warmup streams once before timing
    for (int s = 0; s < NUM_STREAMS; ++s) {
        size_t off = (size_t)s * chunkElems;
        testCUDA(cudaMemcpyAsync(dIn + off, hIn_pin + off, chunkBytes, cudaMemcpyHostToDevice, streams[s]));
    }
    for (int s = 0; s < NUM_STREAMS; ++s) {
        size_t off = (size_t)s * chunkElems;
        sortSmallBatch_k<float><<<chunkN, d, smemBytes, streams[s]>>>(dIn + off, dOut + off, d, chunkN);
    }
    for (int s = 0; s < NUM_STREAMS; ++s) {
        size_t off = (size_t)s * chunkElems;
        testCUDA(cudaMemcpyAsync(hOut_pin + off, dOut + off, chunkBytes, cudaMemcpyDeviceToHost, streams[s]));
    }
    for (int s = 0; s < NUM_STREAMS; ++s) testCUDA(cudaStreamSynchronize(streams[s]));

    memset(hOut_pin, 0, totalBytes);
    testCUDA(cudaDeviceSynchronize());
    t0 = WallClock::now();
    for (int it = 0; it < ITERS; ++it) {
        for (int s = 0; s < NUM_STREAMS; ++s) {
            size_t off = (size_t)s * chunkElems;
            testCUDA(cudaMemcpyAsync(dIn + off, hIn_pin + off, chunkBytes, cudaMemcpyHostToDevice, streams[s]));
        }
        for (int s = 0; s < NUM_STREAMS; ++s) {
            size_t off = (size_t)s * chunkElems;
            sortSmallBatch_k<float><<<chunkN, d, smemBytes, streams[s]>>>(dIn + off, dOut + off, d, chunkN);
        }
        for (int s = 0; s < NUM_STREAMS; ++s) {
            size_t off = (size_t)s * chunkElems;
            testCUDA(cudaMemcpyAsync(hOut_pin + off, dOut + off, chunkBytes, cudaMemcpyDeviceToHost, streams[s]));
        }
        for (int s = 0; s < NUM_STREAMS; ++s) testCUDA(cudaStreamSynchronize(streams[s]));
    }
    double ms_streams = elapsedWallMs(t0, WallClock::now()) / ITERS;
    bool ok_streams = verifyMatch(hOut_pin, hRef);
    allPassed &= ok_streams;

    printf("%-40s | %10.3f | %10.2f | %7.2fx | %s\n",
           "3. Pinned + 8 Streams (Breadth-First)", ms_streams, (2.0 * totalBytes) / (ms_streams * 1e6), baseMs / ms_streams, ok_streams ? "PASS" : "FAIL");
    fprintf(csvFile, "pinned_8streams_bf,%.4f,%.2f,%.2f\n", ms_streams, (2.0 * totalBytes) / (ms_streams * 1e6), baseMs / ms_streams);

    for (int s = 0; s < NUM_STREAMS; ++s) testCUDA(cudaStreamDestroy(streams[s]));

    // 4. Unified Memory (On-Demand Page Faults)
    float *uIn, *uOut;
    testCUDA(cudaMallocManaged(&uIn,  totalBytes));
    testCUDA(cudaMallocManaged(&uOut, totalBytes));
    const int UM_ITERS = 3;
    double sum_um_fault = 0.0;
    volatile float sink = 0.0f;

    for (int it = 0; it < UM_ITERS; ++it) {
        memcpy(uIn, masterIn.data(), totalBytes);
        memset(uOut, 0, totalBytes);
        testCUDA(cudaDeviceSynchronize());

        t0 = WallClock::now();
        sortSmallBatch_k<float><<<N, d, smemBytes>>>(uIn, uOut, d, N);
        testCUDA(cudaDeviceSynchronize());
        float acc = 0.0f;
        for (size_t i = 0; i < totalElems; i += 1024) acc += uOut[i]; // Touch 1 float per 4 KB page
        sink = acc;
        sum_um_fault += elapsedWallMs(t0, WallClock::now());
    }
    (void)sink;
    double ms_um_fault = sum_um_fault / UM_ITERS;
    bool ok_um_fault = verifyMatch(uOut, hRef);
    allPassed &= ok_um_fault;

    printf("%-40s | %10.3f | %10.2f | %7.2fx | %s\n",
           "4. Unified Memory (On-Demand Faults)", ms_um_fault, (2.0 * totalBytes) / (ms_um_fault * 1e6), baseMs / ms_um_fault, ok_um_fault ? "PASS" : "FAIL");
    fprintf(csvFile, "unified_pagefault,%.4f,%.2f,%.2f\n", ms_um_fault, (2.0 * totalBytes) / (ms_um_fault * 1e6), baseMs / ms_um_fault);

    // 5. Unified Memory + Explicit Prefetch (cudaMemPrefetchAsync)
    double sum_um_pref = 0.0;
    for (int it = 0; it < UM_ITERS; ++it) {
        memcpy(uIn, masterIn.data(), totalBytes);
        memset(uOut, 0, totalBytes);
        testCUDA(cudaDeviceSynchronize());

        t0 = WallClock::now();
        testCUDA(prefetchPortable(uIn,  totalBytes, true));
        testCUDA(prefetchPortable(uOut, totalBytes, true));
        sortSmallBatch_k<float><<<N, d, smemBytes>>>(uIn, uOut, d, N);
        testCUDA(prefetchPortable(uOut, totalBytes, false));
        testCUDA(cudaDeviceSynchronize());
        sum_um_pref += elapsedWallMs(t0, WallClock::now());
    }
    double ms_um_pref = sum_um_pref / UM_ITERS;
    bool ok_um_pref = verifyMatch(uOut, hRef);
    allPassed &= ok_um_pref;

    printf("%-40s | %10.3f | %10.2f | %7.2fx | %s\n",
           "5. Unified Memory + PrefetchAsync", ms_um_pref, (2.0 * totalBytes) / (ms_um_pref * 1e6), baseMs / ms_um_pref, ok_um_pref ? "PASS" : "FAIL");
    fprintf(csvFile, "unified_prefetch,%.4f,%.2f,%.2f\n", ms_um_pref, (2.0 * totalBytes) / (ms_um_pref * 1e6), baseMs / ms_um_pref);

    testCUDA(cudaFree(uIn));
    testCUDA(cudaFree(uOut));

    // 6. Mapped (Zero-Copy) Host Memory — Single-Pass Coalesced Case
    float *hIn_map, *hOut_map, *dIn_map, *dOut_map;
    testCUDA(cudaHostAlloc(&hIn_map,  totalBytes, cudaHostAllocMapped));
    testCUDA(cudaHostAlloc(&hOut_map, totalBytes, cudaHostAllocMapped));
    testCUDA(cudaHostGetDevicePointer(&dIn_map,  hIn_map,  0));
    testCUDA(cudaHostGetDevicePointer(&dOut_map, hOut_map, 0));
    memcpy(hIn_map, masterIn.data(), totalBytes);

    sortSmallBatch_k<float><<<N, d, smemBytes>>>(dIn_map, dOut_map, d, N);
    testCUDA(cudaDeviceSynchronize());

    t0 = WallClock::now();
    for (int it = 0; it < ITERS; ++it) {
        sortSmallBatch_k<float><<<N, d, smemBytes>>>(dIn_map, dOut_map, d, N);
        testCUDA(cudaDeviceSynchronize());
    }
    double ms_map = elapsedWallMs(t0, WallClock::now()) / ITERS;
    bool ok_map = verifyMatch(hOut_map, hRef);
    allPassed &= ok_map;

    printf("%-40s | %10.3f | %10.2f | %7.2fx | %s\n",
           "6. Mapped / Zero-Copy (Single-Pass)", ms_map, (2.0 * totalBytes) / (ms_map * 1e6), baseMs / ms_map, ok_map ? "PASS" : "FAIL");
    fprintf(csvFile, "mapped_zerocopy,%.4f,%.2f,%.2f\n", ms_map, (2.0 * totalBytes) / (ms_map * 1e6), baseMs / ms_map);

    free(hIn_page); free(hOut_page);
    testCUDA(cudaFreeHost(hIn_pin)); testCUDA(cudaFreeHost(hOut_pin));
    testCUDA(cudaFreeHost(hIn_map)); testCUDA(cudaFreeHost(hOut_map));
    testCUDA(cudaFree(dIn));         testCUDA(cudaFree(dOut));
    return allPassed;
}

#ifndef P4_NO_MAIN  // check_and_time.cu includes this file for its kernels only
int main() {
    // Must precede any other CUDA call to enable mapped (zero-copy) host memory
    testCUDA(cudaSetDeviceFlags(cudaDeviceMapHost));

    std::vector<int> dValues = {16, 32, 64, 100, 128, 256, 500, 512, 768, 1024};

    FILE* csvKernels = fopen("part2_results.csv", "w");
    fprintf(csvKernels, "mode,type,d,N,tpb,blocks,gpu_merge_ms,cpu_merge_ms,merge_gbs,merge_speedup,gpu_sort_ms,cpu_sort_ms,sort_melems_s,sort_speedup\n");

    bool ok = true;
    ok &= benchmarkPart2Kernels<int>  ("fixed_total_16M", "int",   dValues, true,  1 << 24, csvKernels);
    ok &= benchmarkPart2Kernels<float>("fixed_total_16M", "float", dValues, true,  1 << 24, csvKernels);
    ok &= benchmarkPart2Kernels<int>  ("fixed_N_50k",     "int",   dValues, false, 50000,   csvKernels);
    fclose(csvKernels);

    FILE* csvPipe = fopen("part2_pipeline_results.csv", "w");
    fprintf(csvPipe, "mode,time_ms,eff_gbs,rel_speedup\n");
    ok &= benchmarkPart2Pipeline(csvPipe);
    fclose(csvPipe);

    printf("\nSaved Part 2 outputs to part2_results.csv and part2_pipeline_results.csv\n");
    printf("Part 2 Status: %s\n", ok ? "ALL TESTS PASSED" : "FAILURES DETECTED");
    return ok ? 0 : 1;
}
#endif  // P4_NO_MAIN
