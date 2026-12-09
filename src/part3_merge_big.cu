/******************************************************************************
 * Project 4 — Part 3: Multi-Block Large Merge (Two-Stage GPU Merge Path)
 *
 * Purpose:
 *   Implements Green, McColl & Bader (ICS 2012) for large arrays across multiple
 *   CUDA blocks:
 *   - Baseline: mergeBigNaive_k (global-index binary search in DRAM)
 *   - Stage 1:  partitionBig_k  (global diagonal partitioning across P blocks)
 *   - Stage 2:  mergeBig_k      (sliding-window shared-memory merge per block)
 *   - Benchmark vs. CPU std::merge and CUDA Thrust (thrust::merge)
 *   - Integrated Memory Placement Study: VRAM vs. Pageable vs. Pinned vs. Mapped
 *
 * Main functions and kernels:
 *   Kernels:     mergeBigNaive_k, partitionBig_k, mergeBig_k
 *   Host:        timeTwoStage, runBlockTuningSweep, runScalingStudy,
 *                runMemoryPlacementStudy, main (compiled out when P4_NO_MAIN is defined)
 *
 * Dependencies:
 *   common.cuh (testCUDA, mergePathDiagonal, WallClock, elapsedWallMs), timer.h (Timer),
 *   Thrust (thrust::merge, thrust::device_ptr), the C++ standard library.
 *
 * Build / run:
 *   make ARCH=sm_89, then run the part3 binary; it writes part3_block_tuning.csv,
 *   part3_scaling.csv and part3_memory_placement.csv to the working directory.
 *   check_and_time.cu includes this file with P4_NO_MAIN defined to reuse the kernels.
 *
 * @author Koshik Seeburrun, Alejandro Jackson
 ******************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <vector>
#include <random>
#include <thrust/device_ptr.h>
#include <thrust/merge.h>
#include "common.cuh"
#include "timer.h"

/**
 * Baseline kernel: naive multi-block merge (suboptimal reference from the prompt).
 *
 * Each thread merges exactly one output element. It directly replaces threadIdx.x with
 * the coalesced global index, but its Merge Path binary search probes A and B in DRAM.
 *
 * @tparam T  Key type; must support operator<= and be copyable on the device.
 * @param A     [in]  Sorted input array of lenA elements (device memory).
 * @param lenA  [in]  Length of A, >= 0.
 * @param B     [in]  Sorted input array of lenB elements (device memory).
 * @param lenB  [in]  Length of B, >= 0.
 * @param M     [out] Merged output of lenA + lenB elements (device memory).
 * @pre Launch with 1-D grid and block, any block size, and at least
 *      ceil((lenA + lenB) / blockDim.x) blocks; 0 bytes of dynamic shared memory.
 * @note Writes M[idx] for every idx < lenA + lenB; threads past the end return early.
 * @note Ties take A first, which keeps the merge stable.
 */
template <typename T>
__global__ void mergeBigNaive_k(
    const T* __restrict__ A, int lenA,
    const T* __restrict__ B, int lenB,
    T* __restrict__ M)
{
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    const int n   = lenA + lenB;
    if (idx >= n) return;

    int a_idx, b_idx;
    mergePathDiagonal(A, lenA, B, lenB, idx, a_idx, b_idx);

    if (a_idx < lenA && (b_idx == lenB || A[a_idx] <= B[b_idx])) {
        M[idx] = A[a_idx];
    } else {
        M[idx] = B[b_idx];
    }
}

/**
 * Stage 1 kernel: global partitioning (computes P + 1 diagonal cut points).
 *
 * Thread b finds where diagonal b * chunkSize crosses the Merge Path, so block b of
 * Stage 2 can merge A[A_diag[b]..A_diag[b+1]) with B[B_diag[b]..B_diag[b+1]). The chunk
 * size is aligned to 32 elements (128 bytes) for coalesced Stage 2 writes. Diagonals at
 * or past n, and the last cut b == numBlocksP, are clamped to n.
 *
 * @tparam T  Key type; must support operator<= and be copyable on the device.
 * @param A           [in]  Sorted input array of lenA elements (device memory).
 * @param lenA        [in]  Length of A, >= 0.
 * @param B           [in]  Sorted input array of lenB elements (device memory).
 * @param lenB        [in]  Length of B, >= 0.
 * @param A_diag      [out] numBlocksP + 1 cut points into A (device memory).
 * @param B_diag      [out] numBlocksP + 1 cut points into B (device memory).
 * @param numBlocksP  [in]  Number of Stage 2 blocks P, >= 1.
 * @param chunkSize   [in]  Output elements per Stage 2 block, a multiple of 32, >= 1.
 * @pre Launch with 1-D grid and block covering numBlocksP + 1 threads; 0 bytes of
 *      dynamic shared memory (the callers use 128 threads per block).
 * @note Writes A_diag[b] and B_diag[b] for b in [0, numBlocksP]; both buffers must hold
 *       numBlocksP + 1 ints.
 */
template <typename T>
__global__ void partitionBig_k(
    const T* __restrict__ A, int lenA,
    const T* __restrict__ B, int lenB,
    int* __restrict__ A_diag,
    int* __restrict__ B_diag,
    int numBlocksP, int chunkSize)
{
    const int b = threadIdx.x + blockIdx.x * blockDim.x;
    if (b > numBlocksP) return;

    const int n = lenA + lenB;
    long long rawDiag = (long long)b * chunkSize;
    int diag = (rawDiag >= n || b == numBlocksP) ? n : (int)rawDiag;

    int a_idx, b_idx;
    mergePathDiagonal(A, lenA, B, lenB, diag, a_idx, b_idx);
    A_diag[b] = a_idx;
    B_diag[b] = b_idx;
}

/**
 * Stage 2 kernel: sliding-window shared-memory merge (Green et al., 2012).
 *
 * Block b merges its partition [A_diag[b], A_diag[b+1]) x [B_diag[b], B_diag[b+1]).
 * It repeatedly loads a window of up to W elements of each input into shared memory,
 * lets each thread find its K-element slice with a Merge Path search in shared memory,
 * writes the merged window back to M, then advances by the number of elements consumed.
 * With Z = 256 and K = 5, W = Z * K = 1280 elements => 15 KB shared/block => 6 blocks/SM
 * on L4. An odd K gives gcd(K, 32) == 1, so the sM writes have 0 bank conflicts.
 *
 * @tparam T  Key type; must support operator<= and be copyable on the device.
 * @tparam Z  Threads per block; a multiple of 32 (e.g. 256) and equal to blockDim.x.
 * @tparam K  Elements merged per thread per window; odd (K=5) avoids bank conflicts on sM.
 * @param A       [in]  Sorted input array (device memory).
 * @param B       [in]  Sorted input array (device memory).
 * @param M       [out] Merged output of lenA + lenB elements (device memory).
 * @param A_diag  [in]  P + 1 cut points into A, from partitionBig_k.
 * @param B_diag  [in]  P + 1 cut points into B, from partitionBig_k.
 * @pre Launch with P blocks of exactly Z threads, where P + 1 is the length of the
 *      A_diag and B_diag arrays; shared memory is static, 3 * W * sizeof(T) + 4 bytes,
 *      and the dynamic amount is 0.
 * @note Writes M only inside this block's output range [A_diag[b] + B_diag[b], ...).
 * @note Every thread must reach each __syncthreads(); the window loop is uniform because
 *       the bounds a_curr/a_end/b_curr/b_end are identical across the block.
 */
template <typename T, int Z, int K>
__global__ void mergeBig_k(
    const T* __restrict__ A,
    const T* __restrict__ B,
    T* __restrict__ M,
    const int* __restrict__ A_diag,
    const int* __restrict__ B_diag)
{
    constexpr int W = Z * K;

    __shared__ T   sA[W];
    __shared__ T   sB[W];
    __shared__ T   sM[W];
    __shared__ int s_consumedA;

    const int tid = threadIdx.x;

    // Partition bounds for this block (register-resident, uniform across threads)
    int a_curr = A_diag[blockIdx.x];
    const int a_end = A_diag[blockIdx.x + 1];
    int b_curr = B_diag[blockIdx.x];
    const int b_end = B_diag[blockIdx.x + 1];

    // Uniform sliding-window loop across the block's partition
    while (a_curr < a_end || b_curr < b_end) {
        const int remA   = a_end - a_curr;
        const int remB   = b_end - b_curr;
        const int remOut = remA + remB;
        const int winLen = (remOut < W) ? remOut : W;
        const int loadA  = (remA < winLen) ? remA : winLen;
        const int loadB  = (remB < winLen) ? remB : winLen;

        // Step 1: Coalesced global -> shared load (stride-1, zero bank conflicts)
        #pragma unroll
        for (int idx = tid; idx < W; idx += Z) {
            if (idx < loadA) sA[idx] = A[a_curr + idx];
            if (idx < loadB) sB[idx] = B[b_curr + idx];
        }
        __syncthreads();

        // Step 2: Per-thread Merge Path search in shared memory + merge of K items
        const int startDiag = tid * K;
        int endDiag = startDiag + K;
        if (endDiag > winLen) endDiag = winLen;

        if (startDiag < winLen) {
            int a_loc, b_loc;
            mergePathDiagonal(sA, loadA, sB, loadB, startDiag, a_loc, b_loc);

            #pragma unroll
            for (int j = 0; j < K; ++j) {
                const int outIdx = startDiag + j;
                if (outIdx >= winLen) break;

                // Odd K => gcd(K, 32) == 1 => zero shared-memory bank conflicts on sM write
                if (a_loc < loadA && (b_loc == loadB || sA[a_loc] <= sB[b_loc])) {
                    sM[outIdx] = sA[a_loc++];
                } else {
                    sM[outIdx] = sB[b_loc++];
                }
            }

            // Unique last active thread records total elements consumed from A
            if (endDiag == winLen) {
                s_consumedA = a_loc;
            }
        }
        __syncthreads();

        // Step 3: Coalesced shared -> global write (128-byte aligned stride-1)
        const int out_base = a_curr + b_curr;
        #pragma unroll
        for (int idx = tid; idx < W; idx += Z) {
            if (idx < winLen) {
                M[out_base + idx] = sM[idx];
            }
        }

        // Step 4: Advance window uniformly across all threads in the block
        const int usedA = s_consumedA;
        a_curr += usedA;
        b_curr += (winLen - usedA);
        // Protects sM and s_consumedA from the next window's writes while others still read
        __syncthreads();
    }
}

/**
 * Helper: run the two-stage Merge Path and time Stage 1 and Stage 2 with cudaEvent_t.
 *
 * Does one untimed warm-up pass, then `iters` timed passes; each pass records events
 * around partitionBig_k and around mergeBig_k separately.
 *
 * @tparam T  Key type of the device arrays.
 * @tparam Z  Threads per block for mergeBig_k (also its launch block size).
 * @tparam K  Elements per thread per window for mergeBig_k.
 * @param dA          [in]  Sorted device array A.
 * @param lenA        [in]  Length of A, >= 0.
 * @param dB          [in]  Sorted device array B.
 * @param lenB        [in]  Length of B, >= 0.
 * @param dM          [out] Device output of lenA + lenB elements.
 * @param dAdiag      [out] Device scratch, at least numBlocksP + 1 ints.
 * @param dBdiag      [out] Device scratch, at least numBlocksP + 1 ints.
 * @param numBlocksP  [in]  Number of Stage 2 blocks P, >= 1.
 * @param iters       [in]  Number of timed passes, >= 1.
 * @param stage1Ms    [out] Mean partitionBig_k time per pass, in milliseconds.
 * @param stage2Ms    [out] Mean mergeBig_k time per pass, in milliseconds.
 * @note Overwrites dM, dAdiag and dBdiag. Calls exit() through testCUDA on a CUDA error.
 */
template <typename T, int Z, int K>
void timeTwoStage(
    const T* dA, int lenA,
    const T* dB, int lenB,
    T* dM,
    int* dAdiag, int* dBdiag,
    int numBlocksP, int iters,
    float& stage1Ms, float& stage2Ms)
{
    const int n = lenA + lenB;
    int rawChunk   = (n + numBlocksP - 1) / numBlocksP;
    int chunkSize  = ((rawChunk + 31) / 32) * 32; // 128-byte aligned chunk start
    int partTPB    = 128;
    int partBlocks = (numBlocksP + 1 + partTPB - 1) / partTPB;

    // Warmup
    partitionBig_k<T><<<partBlocks, partTPB>>>(dA, lenA, dB, lenB, dAdiag, dBdiag, numBlocksP, chunkSize);
    mergeBig_k<T, Z, K><<<numBlocksP, Z>>>(dA, dB, dM, dAdiag, dBdiag);
    testCUDA(cudaGetLastError());
    testCUDA(cudaDeviceSynchronize());

    cudaEvent_t e0, e1, e2;
    testCUDA(cudaEventCreate(&e0));
    testCUDA(cudaEventCreate(&e1));
    testCUDA(cudaEventCreate(&e2));

    float sum1 = 0.0f, sum2 = 0.0f;
    for (int it = 0; it < iters; ++it) {
        testCUDA(cudaEventRecord(e0, 0));
        partitionBig_k<T><<<partBlocks, partTPB>>>(dA, lenA, dB, lenB, dAdiag, dBdiag, numBlocksP, chunkSize);
        testCUDA(cudaEventRecord(e1, 0));
        mergeBig_k<T, Z, K><<<numBlocksP, Z>>>(dA, dB, dM, dAdiag, dBdiag);
        testCUDA(cudaEventRecord(e2, 0));
        testCUDA(cudaEventSynchronize(e2));

        float t1 = 0.0f, t2 = 0.0f;
        testCUDA(cudaEventElapsedTime(&t1, e0, e1));
        testCUDA(cudaEventElapsedTime(&t2, e1, e2));
        sum1 += t1;
        sum2 += t2;
    }

    stage1Ms = sum1 / iters;
    stage2Ms = sum2 / iters;

    testCUDA(cudaEventDestroy(e0));
    testCUDA(cudaEventDestroy(e1));
    testCUDA(cudaEventDestroy(e2));
}

/**
 * Experiment 1: block-count and stride tuning sweep (Paper Figure 3 analog).
 *
 * Merges two sorted arrays of 10M floats each (20M total) for P = smCount * m blocks over
 * a list of multipliers m, comparing K=4 (4-way bank conflict on sM) with K=5 (0 bank
 * conflicts, 100% L4 occupancy), both with Z = 256.
 *
 * @param smCount  [in] Number of streaming multiprocessors on the device, >= 1.
 * @return The block count P with the lowest total K=5 time (Stage 1 + Stage 2).
 * @note Writes part3_block_tuning.csv and prints a table to stdout.
 * @note Allocates and frees its own device buffers; the diagonal buffers are sized for
 *       smCount * 128 blocks, which must stay at or above the largest multiplier (64).
 * @warning Exits through testCUDA on a CUDA error. The fopen result is not checked.
 */
int runBlockTuningSweep(int smCount) {
    const int lenA = 10000000; // 10M + 10M = 20M floats
    const int lenB = 10000000;
    const int n    = lenA + lenB;

    std::vector<float> hA(lenA), hB(lenB);
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(0.0f, 1e6f);
    for (int i = 0; i < lenA; ++i) hA[i] = dist(rng);
    for (int i = 0; i < lenB; ++i) hB[i] = dist(rng);
    std::sort(hA.begin(), hA.end());
    std::sort(hB.begin(), hB.end());

    float *dA, *dB, *dM;
    int *dAdiag, *dBdiag;
    const int maxP = smCount * 128;
    testCUDA(cudaMalloc(&dA,     (size_t)lenA * sizeof(float)));
    testCUDA(cudaMalloc(&dB,     (size_t)lenB * sizeof(float)));
    testCUDA(cudaMalloc(&dM,     (size_t)n    * sizeof(float)));
    testCUDA(cudaMalloc(&dAdiag, (size_t)(maxP + 1) * sizeof(int)));
    testCUDA(cudaMalloc(&dBdiag, (size_t)(maxP + 1) * sizeof(int)));

    testCUDA(cudaMemcpy(dA, hA.data(), (size_t)lenA * sizeof(float), cudaMemcpyHostToDevice));
    testCUDA(cudaMemcpy(dB, hB.data(), (size_t)lenB * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<int> multipliers = {1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64};

    FILE* csv = fopen("part3_block_tuning.csv", "w");
    fprintf(csv, "mult_sm,blocks,k4_part_ms,k4_merge_ms,k4_total_ms,k5_part_ms,k5_merge_ms,k5_total_ms,k5_gbs\n");

    printf("====================================================================================================\n");
    printf("PART 3 EXPERIMENT 1: Block-Count & Stride Tuning Sweep (n = 20M floats, SMs = %d, Z = 256)\n", smCount);
    printf("Comparing K=4 (4-way bank conflict on sM) vs K=5 (0 bank conflicts, 100%% L4 occupancy)\n");
    printf("====================================================================================================\n");
    printf("%7s | %6s | %10s | %10s | %10s | %10s | %9s\n",
           "SM Mult", "Blocks", "K=4 Total", "K=5 Part", "K=5 Merge", "K=5 Total", "K=5 GB/s");
    printf("----------------------------------------------------------------------------------------------------\n");

    int bestP = smCount * 4;
    float bestTime = 1e9f;

    for (int mult : multipliers) {
        int P = smCount * mult;
        float k4_s1, k4_s2, k5_s1, k5_s2;
        timeTwoStage<float, 256, 4>(dA, lenA, dB, lenB, dM, dAdiag, dBdiag, P, 30, k4_s1, k4_s2);
        timeTwoStage<float, 256, 5>(dA, lenA, dB, lenB, dM, dAdiag, dBdiag, P, 30, k5_s1, k5_s2);

        float k4_tot = k4_s1 + k4_s2;
        float k5_tot = k5_s1 + k5_s2;
        double gbs   = (2.0 * n * sizeof(float)) / (k5_tot * 1e6);

        printf("%6dx | %6d | %8.4f ms | %8.4f ms | %8.4f ms | %8.4f ms | %7.2f\n",
               mult, P, k4_tot, k5_s1, k5_s2, k5_tot, gbs);

        fprintf(csv, "%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.2f\n",
                mult, P, k4_s1, k4_s2, k4_tot, k5_s1, k5_s2, k5_tot, gbs);

        if (k5_tot < bestTime) {
            bestTime = k5_tot;
            bestP = P;
        }
    }

    fclose(csv);
    printf("--> Best configuration on L4: P = %d blocks (%dx SMs), K = 5, Total = %.4f ms\n\n",
           bestP, bestP / smCount, bestTime);

    testCUDA(cudaFree(dA));
    testCUDA(cudaFree(dB));
    testCUDA(cudaFree(dM));
    testCUDA(cudaFree(dAdiag));
    testCUDA(cudaFree(dBdiag));
    return bestP;
}

/**
 * Experiment 2: large merge scaling study (CPU vs. Naive vs. Two-Stage vs. Thrust).
 *
 * For each total size d in a fixed list (200,000 up to 100,000,000) it merges two random
 * sorted arrays of d/2 and d - d/2 elements with std::merge, mergeBigNaive_k, the
 * two-stage kernels and thrust::merge. All three GPU outputs are compared with the CPU
 * result exactly, so every timing is of a verified result.
 *
 * @tparam T  Key type (the callers use int and float).
 * @param typeName  [in]  Label for the type, printed and written to the CSV.
 * @param bestP     [in]  Stage 2 block count P, >= 1, from runBlockTuningSweep.
 * @param csv       [out] Open CSV stream; one row is appended per size.
 * @return true if every size passed the exact-match check.
 * @note Allocates and frees device buffers per size; prints a table to stdout.
 * @warning Exits through testCUDA on a CUDA error; a failed Thrust check is also
 *          reported on stderr.
 */
template <typename T>
bool runScalingStudy(const char* typeName, int bestP, FILE* csv) {
    std::vector<int> sizes = {
        200000, 500000, 1000000, 2000000, 5000000,
        10000000, 20000000, 40000000, 60000000, 80000000, 100000000
    };

    printf("========================================================================================================================\n");
    printf("PART 3 EXPERIMENT 2: Large Merge Scaling Study | TYPE: %s | Two-Stage P = %d blocks (Z=256, K=5)\n", typeName, bestP);
    printf("========================================================================================================================\n");
    printf("%10s | %9s | %9s | %8s | %8s | %9s | %9s | %7s | %8s | %6s\n",
           "d (total)", "CPU(ms)", "Naive(ms)", "Part(ms)", "Mrg(ms)", "2Stg(ms)", "Thrst(ms)",
           "2StgGB/s", "vsThrst", "Check");
    printf("------------------------------------------------------------------------------------------------------------------------\n");

    std::mt19937 rng(2026);
    std::uniform_int_distribution<int> dist(0, 50000000);
    bool allPassed = true;

    for (int d : sizes) {
        int lenA  = d / 2;
        int lenB  = d - lenA;
        int iters = (d <= 20000000) ? 20 : 10;

        std::vector<T> hA(lenA), hB(lenB), hRef(d), hOut(d);
        for (int i = 0; i < lenA; ++i) hA[i] = static_cast<T>(dist(rng)) / static_cast<T>(3);
        for (int i = 0; i < lenB; ++i) hB[i] = static_cast<T>(dist(rng)) / static_cast<T>(3);
        std::sort(hA.begin(), hA.end());
        std::sort(hB.begin(), hB.end());

        // 1. CPU sequential merge (course timer.h)
        Timer cpuTimer;
        cpuTimer.start();
        std::merge(hA.begin(), hA.end(), hB.begin(), hB.end(), hRef.begin());
        cpuTimer.add();
        double cpuMs = cpuTimer.getsum() * 1000.0;

        T *dA, *dB, *dM_naive, *dM_2stg, *dM_thrust;
        int *dAdiag, *dBdiag;
        testCUDA(cudaMalloc(&dA,        (size_t)lenA * sizeof(T)));
        testCUDA(cudaMalloc(&dB,        (size_t)lenB * sizeof(T)));
        testCUDA(cudaMalloc(&dM_naive,  (size_t)d    * sizeof(T)));
        testCUDA(cudaMalloc(&dM_2stg,   (size_t)d    * sizeof(T)));
        testCUDA(cudaMalloc(&dM_thrust, (size_t)d    * sizeof(T)));
        testCUDA(cudaMalloc(&dAdiag,    (size_t)(bestP + 1) * sizeof(int)));
        testCUDA(cudaMalloc(&dBdiag,    (size_t)(bestP + 1) * sizeof(int)));

        testCUDA(cudaMemcpy(dA, hA.data(), (size_t)lenA * sizeof(T), cudaMemcpyHostToDevice));
        testCUDA(cudaMemcpy(dB, hB.data(), (size_t)lenB * sizeof(T), cudaMemcpyHostToDevice));

        cudaEvent_t start, stop;
        testCUDA(cudaEventCreate(&start));
        testCUDA(cudaEventCreate(&stop));

        // 2. Naive Multi-Block GPU Merge
        int naiveTPB    = 256;
        int naiveBlocks = (d + naiveTPB - 1) / naiveTPB;
        mergeBigNaive_k<T><<<naiveBlocks, naiveTPB>>>(dA, lenA, dB, lenB, dM_naive);
        testCUDA(cudaGetLastError());
        testCUDA(cudaDeviceSynchronize());

        testCUDA(cudaEventRecord(start, 0));
        for (int it = 0; it < iters; ++it) {
            mergeBigNaive_k<T><<<naiveBlocks, naiveTPB>>>(dA, lenA, dB, lenB, dM_naive);
        }
        testCUDA(cudaEventRecord(stop, 0));
        testCUDA(cudaEventSynchronize(stop));
        float naiveTot = 0.0f;
        testCUDA(cudaEventElapsedTime(&naiveTot, start, stop));
        float naiveMs = naiveTot / iters;

        // 3. Two-Stage GPU Merge Path
        float partMs = 0.0f, mergeMs = 0.0f;
        timeTwoStage<T, 256, 5>(dA, lenA, dB, lenB, dM_2stg, dAdiag, dBdiag, bestP, iters, partMs, mergeMs);
        float twoStageMs = partMs + mergeMs;

        // 4. CUDA Thrust Merge (modern CUB-backed reference)
        thrust::device_ptr<T> tA(dA), tB(dB), tM(dM_thrust);
        thrust::merge(tA, tA + lenA, tB, tB + lenB, tM);
        testCUDA(cudaDeviceSynchronize());

        testCUDA(cudaEventRecord(start, 0));
        for (int it = 0; it < iters; ++it) {
            thrust::merge(tA, tA + lenA, tB, tB + lenB, tM);
        }
        testCUDA(cudaEventRecord(stop, 0));
        testCUDA(cudaEventSynchronize(stop));
        float thrustTot = 0.0f;
        testCUDA(cudaEventElapsedTime(&thrustTot, start, stop));
        float thrustMs = thrustTot / iters;

        // Verify exact match against CPU reference
        testCUDA(cudaMemcpy(hOut.data(), dM_2stg, (size_t)d * sizeof(T), cudaMemcpyDeviceToHost));
        bool ok2Stg = (hOut == hRef);
        testCUDA(cudaMemcpy(hOut.data(), dM_naive, (size_t)d * sizeof(T), cudaMemcpyDeviceToHost));
        bool okNaive = (hOut == hRef);
        // The Thrust output is checked too, so the Thrust column is a timing of a verified result.
        testCUDA(cudaMemcpy(hOut.data(), dM_thrust, (size_t)d * sizeof(T), cudaMemcpyDeviceToHost));
        bool okThrust = (hOut == hRef);
        if (!okThrust) fprintf(stderr, "thrust::merge output differs from the CPU reference at d=%d\n", d);
        bool ok = ok2Stg && okNaive && okThrust;
        allPassed &= ok;

        double twoStageGBs = (2.0 * d * sizeof(T)) / (twoStageMs * 1e6);
        double ratioThrust = thrustMs / twoStageMs;
        double spdCpu      = cpuMs / twoStageMs;

        printf("%10d | %9.2f | %9.4f | %8.4f | %8.4f | %9.4f | %9.4f | %7.2f | %7.2fx | %s\n",
               d, cpuMs, naiveMs, partMs, mergeMs, twoStageMs, thrustMs,
               twoStageGBs, ratioThrust, ok ? "PASS" : "FAIL");

        fprintf(csv, "%s,%d,%.4f,%.6f,%.6f,%.6f,%.6f,%.6f,%.2f,%.2f,%.2f\n",
                typeName, d, cpuMs, naiveMs, partMs, mergeMs, twoStageMs, thrustMs,
                twoStageGBs, spdCpu, ratioThrust);

        testCUDA(cudaEventDestroy(start));
        testCUDA(cudaEventDestroy(stop));
        testCUDA(cudaFree(dA));
        testCUDA(cudaFree(dB));
        testCUDA(cudaFree(dM_naive));
        testCUDA(cudaFree(dM_2stg));
        testCUDA(cudaFree(dM_thrust));
        testCUDA(cudaFree(dAdiag));
        testCUDA(cudaFree(dBdiag));
    }
    printf("\n");
    return allPassed;
}

/**
 * Experiment 3: integrated memory placement study for large merge (n = 20M floats).
 *
 * Compares GPU VRAM, Pageable E2E, Pinned E2E, and Mapped Zero-Copy on both Two-Stage
 * (coalesced shared-mem) and Naive (repeated uncoalesced probes). Each variant starts
 * from an output filled with 0xFF bytes and is checked byte for byte against std::merge.
 *
 * @param bestP  [in]  Stage 2 block count P, >= 1, from runBlockTuningSweep.
 * @param csv    [out] Open CSV stream; one row per variant (mode,time_ms,eff_gbs).
 * @return true if all six variants matched the CPU reference.
 * @note Allocates pageable, pinned (cudaHostAllocMapped) and device buffers and frees
 *       them before returning; prints a table and three summary ratios to stdout.
 * @warning main() must call cudaSetDeviceFlags(cudaDeviceMapHost) first. Exits through
 *          testCUDA on a CUDA error. Variant 6 is a single launch with no warm-up.
 */
bool runMemoryPlacementStudy(int bestP, FILE* csv) {
    const int lenA = 10000000, lenB = 10000000, n = lenA + lenB; // 80 MB in + 80 MB out
    const int chunkSize  = (((n + bestP - 1) / bestP + 31) / 32) * 32;
    const int partBlocks = (bestP + 1 + 127) / 128;
    const int naiveBlocks = (n + 255) / 256;
    const int ITERS = 5;
    const double bytes2x = 2.0 * n * sizeof(float);

    printf("==========================================================================================\n");
    printf("PART 3 EXPERIMENT 3: Memory Placement Analysis (Large Merge, n = 20M floats, P = %d)\n", bestP);
    printf("==========================================================================================\n");
    printf("%-46s | %10s | %10s | %s\n", "Kernel & Memory Placement", "Time (ms)", "Eff. GB/s", "Check");
    printf("------------------------------------------------------------------------------------------\n");

    std::vector<float> hA_src(lenA), hB_src(lenB), hRef(n);
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(0.0f, 1e6f);
    for (int i = 0; i < lenA; ++i) hA_src[i] = dist(rng);
    for (int i = 0; i < lenB; ++i) hB_src[i] = dist(rng);
    std::sort(hA_src.begin(), hA_src.end());
    std::sort(hB_src.begin(), hB_src.end());
    std::merge(hA_src.begin(), hA_src.end(), hB_src.begin(), hB_src.end(), hRef.begin());

    // Pageable host buffers
    float* hA_page = (float*)malloc((size_t)lenA * sizeof(float));
    float* hB_page = (float*)malloc((size_t)lenB * sizeof(float));
    float* hM_page = (float*)malloc((size_t)n    * sizeof(float));
    memcpy(hA_page, hA_src.data(), (size_t)lenA * sizeof(float));
    memcpy(hB_page, hB_src.data(), (size_t)lenB * sizeof(float));

    // Pinned + Mapped host buffers
    float *hA_pin, *hB_pin, *hM_pin;
    testCUDA(cudaHostAlloc(&hA_pin, (size_t)lenA * sizeof(float), cudaHostAllocMapped));
    testCUDA(cudaHostAlloc(&hB_pin, (size_t)lenB * sizeof(float), cudaHostAllocMapped));
    testCUDA(cudaHostAlloc(&hM_pin, (size_t)n    * sizeof(float), cudaHostAllocMapped));
    memcpy(hA_pin, hA_src.data(), (size_t)lenA * sizeof(float));
    memcpy(hB_pin, hB_src.data(), (size_t)lenB * sizeof(float));

    float *dA_map, *dB_map, *dM_map;
    testCUDA(cudaHostGetDevicePointer(&dA_map, hA_pin, 0));
    testCUDA(cudaHostGetDevicePointer(&dB_map, hB_pin, 0));
    testCUDA(cudaHostGetDevicePointer(&dM_map, hM_pin, 0));

    // GPU VRAM buffers
    float *dA, *dB, *dM;
    int *dAdiag, *dBdiag;
    testCUDA(cudaMalloc(&dA,     (size_t)lenA * sizeof(float)));
    testCUDA(cudaMalloc(&dB,     (size_t)lenB * sizeof(float)));
    testCUDA(cudaMalloc(&dM,     (size_t)n    * sizeof(float)));
    testCUDA(cudaMalloc(&dAdiag, (size_t)(bestP + 1) * sizeof(int)));
    testCUDA(cudaMalloc(&dBdiag, (size_t)(bestP + 1) * sizeof(int)));

    testCUDA(cudaMemcpy(dA, hA_pin, (size_t)lenA * sizeof(float), cudaMemcpyHostToDevice));
    testCUDA(cudaMemcpy(dB, hB_pin, (size_t)lenB * sizeof(float), cudaMemcpyHostToDevice));

    bool allPassed = true;

    // Every check below starts from an output filled with 0xFF bytes (a NaN, outside the
    // key range), so a missed write cannot pass by reusing an earlier variant's result.
    // The fills happen outside the timed loops.

    // 1. Two-Stage in GPU VRAM (kernel only)
    testCUDA(cudaMemset(dM, 0xFF, (size_t)n * sizeof(float)));
    partitionBig_k<float><<<partBlocks, 128>>>(dA, lenA, dB, lenB, dAdiag, dBdiag, bestP, chunkSize);
    mergeBig_k<float, 256, 5><<<bestP, 256>>>(dA, dB, dM, dAdiag, dBdiag);
    testCUDA(cudaGetLastError());
    testCUDA(cudaDeviceSynchronize());
    testCUDA(cudaMemcpy(hM_page, dM, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
    bool ok_vram2 = (memcmp(hM_page, hRef.data(), (size_t)n * sizeof(float)) == 0);
    allPassed &= ok_vram2;

    auto t0 = WallClock::now();
    for (int it = 0; it < ITERS; ++it) {
        partitionBig_k<float><<<partBlocks, 128>>>(dA, lenA, dB, lenB, dAdiag, dBdiag, bestP, chunkSize);
        mergeBig_k<float, 256, 5><<<bestP, 256>>>(dA, dB, dM, dAdiag, dBdiag);
    }
    testCUDA(cudaDeviceSynchronize());
    double ms_vram_2stg = elapsedWallMs(t0, WallClock::now()) / ITERS;
    printf("%-46s | %10.3f | %10.2f | %s\n", "1. Two-Stage Merge (GPU VRAM, kernel only)",
           ms_vram_2stg, bytes2x / (ms_vram_2stg * 1e6), ok_vram2 ? "PASS" : "FAIL");
    fprintf(csv, "twostage_vram_kernel,%.4f,%.2f\n", ms_vram_2stg, bytes2x / (ms_vram_2stg * 1e6));

    // 2. Two-Stage End-to-End (Pageable H2D + Kernel + D2H)
    testCUDA(cudaMemset(dM, 0xFF, (size_t)n * sizeof(float)));
    memset(hM_page, 0xFF, (size_t)n * sizeof(float));
    t0 = WallClock::now();
    for (int it = 0; it < ITERS; ++it) {
        testCUDA(cudaMemcpy(dA, hA_page, (size_t)lenA * sizeof(float), cudaMemcpyHostToDevice));
        testCUDA(cudaMemcpy(dB, hB_page, (size_t)lenB * sizeof(float), cudaMemcpyHostToDevice));
        partitionBig_k<float><<<partBlocks, 128>>>(dA, lenA, dB, lenB, dAdiag, dBdiag, bestP, chunkSize);
        mergeBig_k<float, 256, 5><<<bestP, 256>>>(dA, dB, dM, dAdiag, dBdiag);
        testCUDA(cudaMemcpy(hM_page, dM, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
    }
    testCUDA(cudaDeviceSynchronize());
    double ms_page_e2e = elapsedWallMs(t0, WallClock::now()) / ITERS;
    bool ok_page = (memcmp(hM_page, hRef.data(), (size_t)n * sizeof(float)) == 0);
    allPassed &= ok_page;
    printf("%-46s | %10.3f | %10.2f | %s\n", "2. Two-Stage Merge (Pageable H2D+Krn+D2H)",
           ms_page_e2e, bytes2x / (ms_page_e2e * 1e6), ok_page ? "PASS" : "FAIL");
    fprintf(csv, "twostage_pageable_e2e,%.4f,%.2f\n", ms_page_e2e, bytes2x / (ms_page_e2e * 1e6));

    // 3. Two-Stage End-to-End (Pinned H2D + Kernel + D2H)
    testCUDA(cudaMemset(dM, 0xFF, (size_t)n * sizeof(float)));
    memset(hM_pin, 0xFF, (size_t)n * sizeof(float));
    t0 = WallClock::now();
    for (int it = 0; it < ITERS; ++it) {
        testCUDA(cudaMemcpy(dA, hA_pin, (size_t)lenA * sizeof(float), cudaMemcpyHostToDevice));
        testCUDA(cudaMemcpy(dB, hB_pin, (size_t)lenB * sizeof(float), cudaMemcpyHostToDevice));
        partitionBig_k<float><<<partBlocks, 128>>>(dA, lenA, dB, lenB, dAdiag, dBdiag, bestP, chunkSize);
        mergeBig_k<float, 256, 5><<<bestP, 256>>>(dA, dB, dM, dAdiag, dBdiag);
        testCUDA(cudaMemcpy(hM_pin, dM, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
    }
    testCUDA(cudaDeviceSynchronize());
    double ms_pin_e2e = elapsedWallMs(t0, WallClock::now()) / ITERS;
    bool ok_pin = (memcmp(hM_pin, hRef.data(), (size_t)n * sizeof(float)) == 0);
    allPassed &= ok_pin;
    printf("%-46s | %10.3f | %10.2f | %s\n", "3. Two-Stage Merge (Pinned H2D+Krn+D2H)",
           ms_pin_e2e, bytes2x / (ms_pin_e2e * 1e6), ok_pin ? "PASS" : "FAIL");
    fprintf(csv, "twostage_pinned_e2e,%.4f,%.2f\n", ms_pin_e2e, bytes2x / (ms_pin_e2e * 1e6));

    // 4. Two-Stage on Mapped Zero-Copy (coalesced single-pass over PCIe)
    memset(hM_pin, 0xFF, (size_t)n * sizeof(float));
    t0 = WallClock::now();
    for (int it = 0; it < ITERS; ++it) {
        partitionBig_k<float><<<partBlocks, 128>>>(dA_map, lenA, dB_map, lenB, dAdiag, dBdiag, bestP, chunkSize);
        mergeBig_k<float, 256, 5><<<bestP, 256>>>(dA_map, dB_map, dM_map, dAdiag, dBdiag);
        testCUDA(cudaDeviceSynchronize());
    }
    double ms_map_2stg = elapsedWallMs(t0, WallClock::now()) / ITERS;
    bool ok_map2 = (memcmp(hM_pin, hRef.data(), (size_t)n * sizeof(float)) == 0);
    allPassed &= ok_map2;
    printf("%-46s | %10.3f | %10.2f | %s\n", "4. Two-Stage Merge (Mapped Zero-Copy)",
           ms_map_2stg, bytes2x / (ms_map_2stg * 1e6), ok_map2 ? "PASS" : "FAIL");
    fprintf(csv, "twostage_mapped,%.4f,%.2f\n", ms_map_2stg, bytes2x / (ms_map_2stg * 1e6));

    // 5. Naive Merge in GPU VRAM (kernel only)
    testCUDA(cudaMemset(dM, 0xFF, (size_t)n * sizeof(float)));
    mergeBigNaive_k<float><<<naiveBlocks, 256>>>(dA, lenA, dB, lenB, dM);
    testCUDA(cudaGetLastError());
    testCUDA(cudaDeviceSynchronize());
    testCUDA(cudaMemcpy(hM_page, dM, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
    bool ok_vramN = (memcmp(hM_page, hRef.data(), (size_t)n * sizeof(float)) == 0);
    allPassed &= ok_vramN;
    t0 = WallClock::now();
    for (int it = 0; it < ITERS; ++it) {
        mergeBigNaive_k<float><<<naiveBlocks, 256>>>(dA, lenA, dB, lenB, dM);
    }
    testCUDA(cudaDeviceSynchronize());
    double ms_vram_naive = elapsedWallMs(t0, WallClock::now()) / ITERS;
    printf("%-46s | %10.3f | %10.2f | %s\n", "5. Naive Merge (GPU VRAM, kernel only)",
           ms_vram_naive, bytes2x / (ms_vram_naive * 1e6), ok_vramN ? "PASS" : "FAIL");
    fprintf(csv, "naive_vram_kernel,%.4f,%.2f\n", ms_vram_naive, bytes2x / (ms_vram_naive * 1e6));

    // 6. Naive Merge on Mapped Zero-Copy (uncoalesced probes cross PCIe directly)
    memset(hM_pin, 0xFF, (size_t)n * sizeof(float));
    t0 = WallClock::now();
    mergeBigNaive_k<float><<<naiveBlocks, 256>>>(dA_map, lenA, dB_map, lenB, dM_map);
    testCUDA(cudaDeviceSynchronize());
    double ms_map_naive = elapsedWallMs(t0, WallClock::now());
    bool ok_mapN = (memcmp(hM_pin, hRef.data(), (size_t)n * sizeof(float)) == 0);
    allPassed &= ok_mapN;
    printf("%-46s | %10.3f | %10.2f | %s\n", "6. Naive Merge (Mapped Zero-Copy — CAUTION)",
           ms_map_naive, bytes2x / (ms_map_naive * 1e6), ok_mapN ? "PASS" : "FAIL");
    fprintf(csv, "naive_mapped,%.4f,%.2f\n", ms_map_naive, bytes2x / (ms_map_naive * 1e6));

    printf("\n--> Pinned E2E speedup over Pageable E2E:        %.2fx\n", ms_page_e2e / ms_pin_e2e);
    printf("--> Slowdown of Mapped Naive vs VRAM Two-Stage:  %.1fx slower!\n", ms_map_naive / ms_vram_2stg);
    printf("--> Slowdown of Mapped Naive vs Mapped Two-Stage: %.1fx slower!\n\n", ms_map_naive / ms_map_2stg);

    free(hA_page); free(hB_page); free(hM_page);
    testCUDA(cudaFreeHost(hA_pin)); testCUDA(cudaFreeHost(hB_pin)); testCUDA(cudaFreeHost(hM_pin));
    testCUDA(cudaFree(dA)); testCUDA(cudaFree(dB)); testCUDA(cudaFree(dM));
    testCUDA(cudaFree(dAdiag)); testCUDA(cudaFree(dBdiag));
    return allPassed;
}

#ifndef P4_NO_MAIN  // check_and_time.cu includes this file for its kernels only
/**
 * Runs all three Part 3 experiments and writes their CSV files.
 *
 * Order: block tuning sweep (picks P), scaling study for int and float, memory placement
 * study.
 *
 * @return 0 if every check passed, 1 otherwise.
 * @note Writes part3_block_tuning.csv, part3_scaling.csv and part3_memory_placement.csv
 *       in the working directory.
 * @warning Exits through testCUDA on a CUDA error. Uses device 0 only.
 */
int main() {
    // Must precede any other CUDA call to enable mapped (zero-copy) host memory
    testCUDA(cudaSetDeviceFlags(cudaDeviceMapHost));

    cudaDeviceProp prop;
    testCUDA(cudaGetDeviceProperties(&prop, 0));

    int bestP = runBlockTuningSweep(prop.multiProcessorCount);

    FILE* csvScale = fopen("part3_scaling.csv", "w");
    fprintf(csvScale, "type,d,cpu_ms,naive_ms,part_ms,merge_ms,twostage_ms,thrust_ms,twostage_gbs,speedup_cpu,ratio_vs_thrust\n");

    bool ok = true;
    ok &= runScalingStudy<int>  ("int",   bestP, csvScale);
    ok &= runScalingStudy<float>("float", bestP, csvScale);
    fclose(csvScale);

    FILE* csvMem = fopen("part3_memory_placement.csv", "w");
    fprintf(csvMem, "mode,time_ms,eff_gbs\n");
    ok &= runMemoryPlacementStudy(bestP, csvMem);
    fclose(csvMem);

    printf("Saved Part 3 outputs to part3_block_tuning.csv, part3_scaling.csv, and part3_memory_placement.csv\n");
    printf("Part 3 Status: %s\n", ok ? "ALL TESTS PASSED" : "FAILURES DETECTED");
    return ok ? 0 : 1;
}
#endif  // P4_NO_MAIN
