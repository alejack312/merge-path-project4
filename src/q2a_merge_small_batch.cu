#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "batch_merge.cuh"
#include "check.h"
#include "cpu_ref.h"
#include "data_gen.h"
#include "cuda_utils.h"

/** @brief The kernel for merging small batches of size d.
*
* @param M: input array, N pairs back to back, each [A_i | B_i] of size d
* @param out: output array
* @param N: number of pairs
* @param d: size of each pair
* @param nA: size of each A_i
*
* @return void
*
* @note Qt is the pair within this block
* @note tidx is the output slot within that pair
* @note gbx is the global pair index, (the i in A_i, B_i)
* @note ppb is the pairs per block
* @note gbx steps by gridDim.x * ppb so any number of blocks covers every 
* pair exactly once
*/
template <typename T>
__global__ void mergeSmallBatch_k(
    const T* M, 
    T* out, 
    size_t N, 
    size_t d, 
    size_t nA) {
       const size_t ppb  = batch_ppb(d);        // pairs per block
       const size_t Qt   = threadIdx.x / d;     // pair within this block
       const size_t tidx = threadIdx.x % d;     // output slot within that pair
       
       // Grid-stride loop 
       for (size_t gbx = Qt + blockIdx.x * ppb; gbx < N; gbx += gridDim.x * ppb) {
        out[gbx * d + tidx] = merge_batch_element(M, d, nA, gbx, tidx);
       } 
    }

// ---------------------------------------------------------------------------
// Driver (host code). Everything above this line is the graded kernel.
//
//   ./q2a --verify [--quick]  correctness vs std::merge, several grid sizes
//   ./q2a --sweep [--warmup-ms W] [--reverse]
//                             CSV of median kernel time vs d (N = 10000 pairs).
//                             Before timing each d the kernel runs back to back for W ms
//                             (default 3000) so the GPU reaches its sustained clock; see
//                             results/TIMING_NOTES.md. unix_ms lets rows be matched to an
//                             nvidia-smi clock log. --reverse runs d from large to small.
// ---------------------------------------------------------------------------

/**
 * @brief Builds N random pairs of size d on the host, plus the std::merge answer.
 * @param M     Out: flat input, each pair laid out [A_i | B_i].
 * @param want  Out: flat expected output (empty if not requested).
 */
static void make_batch(size_t N, size_t d, size_t nA, std::mt19937& rng,
                       std::vector<int>& M, std::vector<int>* want)
{
    const int maxKey = 50;  // small range -> many ties, A must win them
    M.clear();
    M.reserve(N * d);
    if (want) { want->clear(); want->reserve(N * d); }
    for (size_t i = 0; i < N; ++i) {
        std::vector<int> A = random_sorted(nA, maxKey, rng);
        std::vector<int> B = random_sorted(d - nA, maxKey, rng);
        M.insert(M.end(), A.begin(), A.end());
        M.insert(M.end(), B.begin(), B.end());
        if (want) {
            std::vector<int> ref = cpu_merge(A, B);
            want->insert(want->end(), ref.begin(), ref.end());
        }
    }
}

/**
 * @brief Copies M to the GPU, launches mergeSmallBatch_k with numBlocks blocks, copies back.
 * @return The flat output, N pairs of size d.
 */
static std::vector<int> run_gpu(const std::vector<int>& M, size_t N, size_t d, size_t nA,
                                size_t numBlocks)
{
    int *dM = nullptr, *dOut = nullptr;
    const size_t bytes = N * d * sizeof(int);
    CUDA_CHECK(cudaMalloc(&dM, bytes));
    CUDA_CHECK(cudaMalloc(&dOut, bytes));
    CUDA_CHECK(cudaMemcpy(dM, M.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dOut, 0xFF, bytes));  // -1 everywhere: unwritten slots show up

    mergeSmallBatch_k<<<(unsigned)numBlocks, (unsigned)batch_tpb(d)>>>(dM, dOut, N, d, nA);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int> out(N * d);
    CUDA_CHECK(cudaMemcpy(out.data(), dOut, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(dM));
    CUDA_CHECK(cudaFree(dOut));
    return out;
}

/** @brief Correctness: every d, several nA splits, too few / exact / too many blocks. */
static int verify(bool quick, std::mt19937& rng)
{
    const size_t N = 1001;  // not a multiple of pairs-per-block for most d
    const std::vector<size_t> ds = quick ? std::vector<size_t>{2, 3, 100, 1000, 1024}
                                         : std::vector<size_t>{1, 2, 3, 5, 100, 513, 1000, 1024};
    int failures = 0, cases = 0;
    for (size_t d : ds) {
        const size_t ppb = batch_ppb(d);
        const size_t exact = (N + ppb - 1) / ppb;
        const size_t blockCounts[] = {1, 7, exact, 3 * exact, 65535};
        const size_t nAs[] = {0, d / 2, std::uniform_int_distribution<size_t>(0, d)(rng), d};
        for (size_t nA : nAs) {
            std::vector<int> M, want;
            make_batch(N, d, nA, rng, M, &want);
            for (size_t nb : blockCounts) {
                std::vector<int> got = run_gpu(M, N, d, nA, nb);
                const std::string label = "q2a d=" + std::to_string(d) + " nA=" +
                                          std::to_string(nA) + " blocks=" + std::to_string(nb);
                ++cases;
                if (!check_equal(label.c_str(), got, want)) ++failures;
            }
        }
    }
    std::printf("%d / %d cases passed\n", cases - failures, cases);
    std::printf(failures == 0 ? "PASS\n" : "FAIL\n");
    return failures == 0 ? 0 : 1;
}

/** @brief Milliseconds since the Unix epoch, to line rows up with an nvidia-smi log. */
static long long unix_ms()
{
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

/**
 * @brief Timing: per d, warm up for warmupMs, then median of 20 launches (kernel time only).
 * @param warmupMs  Back-to-back launches before timing, so every d is measured at the
 *                  GPU's sustained clock instead of whatever state the previous d left.
 * @param reverse   Run d from large to small, to check the curve does not depend on order.
 */
static int sweep(std::mt19937& rng, int warmupMs, bool reverse)
{
    const size_t N = 10000;
    std::vector<size_t> ds = {2, 4, 8, 16, 32, 64, 100, 128, 256, 512, 513, 768, 1000, 1024};
    if (reverse) std::reverse(ds.begin(), ds.end());
    std::printf("question,d,N,nA,tpb,numBlocks,median_ms,ns_per_elem,warmup_ms,unix_ms\n");
    for (size_t d : ds) {
        const size_t nA = d / 2, ppb = batch_ppb(d), tpb = batch_tpb(d);
        const size_t numBlocks = (N + ppb - 1) / ppb;
        std::vector<int> M;
        make_batch(N, d, nA, rng, M, nullptr);

        int *dM = nullptr, *dOut = nullptr;
        const size_t bytes = N * d * sizeof(int);
        CUDA_CHECK(cudaMalloc(&dM, bytes));
        CUDA_CHECK(cudaMalloc(&dOut, bytes));
        CUDA_CHECK(cudaMemcpy(dM, M.data(), bytes, cudaMemcpyHostToDevice));
        auto launch = [&] {
            mergeSmallBatch_k<<<(unsigned)numBlocks, (unsigned)tpb>>>(dM, dOut, N, d, nA);
        };

        // Warm-up: keep the GPU busy until it settles at its sustained clock.
        const auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(warmupMs)) {
            for (int k = 0; k < 50; ++k) launch();
            CUDA_CHECK_LAUNCH();
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        const float ms = time_kernel_ms(launch);
        CUDA_CHECK(cudaFree(dM));
        CUDA_CHECK(cudaFree(dOut));
        std::printf("q2a,%zu,%zu,%zu,%zu,%zu,%.6f,%.4f,%d,%lld\n", d, N, nA, tpb, numBlocks, ms,
                    ms * 1e6 / double(N * d), warmupMs, unix_ms());
        std::fflush(stdout);
    }
    return 0;
}

int main(int argc, char** argv)
{
    bool doSweep = false, quick = false, reverse = false;
    int warmupMs = 3000;
    for (int a = 1; a < argc; ++a) {
        if (!std::strcmp(argv[a], "--sweep")) doSweep = true;
        else if (!std::strcmp(argv[a], "--quick")) quick = true;
        else if (!std::strcmp(argv[a], "--reverse")) reverse = true;
        else if (!std::strcmp(argv[a], "--warmup-ms") && a + 1 < argc) warmupMs = std::atoi(argv[++a]);
        else if (std::strcmp(argv[a], "--verify")) {
            std::printf("usage: %s [--verify [--quick] | --sweep [--warmup-ms W] [--reverse]]\n",
                        argv[0]);
            return 2;
        }
    }
    const unsigned seed = 20261202;
    std::mt19937 rng(seed);
    print_device_info();
    std::printf("seed %u\n", seed);
    return doSweep ? sweep(rng, warmupMs, reverse) : verify(quick, rng);
}
