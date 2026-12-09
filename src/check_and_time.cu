/******************************************************************************
 * Project 4 — Verification and timing harness for the kernels in
 * part1_merge_small.cu, part2_batch_merge_sort.cu and part3_merge_big.cu.
 *
 * Main functions: main (argument parsing), runVerify (edge-case checks), runSweep
 * (timed sweeps over d), plus the launchers and the timing helpers medianMs,
 * meanBackToBackMs and timeWith.
 *
 * Dependencies: the three part files above (and through them common.cuh and timer.h),
 * Thrust for the q3_thrust baseline, and the C++ standard library.
 *
 * Build / run: make ARCH=sm_89, then run the check_and_time binary with the options below,
 * e.g. `check_and_time --verify --quick` or `check_and_time --sweep q3 --csv q3.csv`.
 * Exit code: 0 on success, 1 if any output was wrong, 2 on a usage error.
 *
 * @author Koshik Seeburrun, Alejandro Jackson
 *
 * The part files are included with P4_NO_MAIN, so this file reuses the exact
 * kernels the experiments time. It adds two things the experiments lack:
 *
 *   --verify [--quick]
 *       Edge cases checked bit-for-bit against std::merge / std::sort:
 *       uneven splits (|A| = 0, 1, d/2, d-1, d), d not a power of two,
 *       heavy duplicates (keys in [0,3], A wins ties), every A < every B
 *       and every B < every A, and N not a multiple of pairs per block.
 *       --quick keeps the sizes small enough for compute-sanitizer.
 *
 *   --sweep q1|q2a|q2b|q3 [--n N] [--reverse] [--warmup-ms MS] [--csv PATH]
 *       For each d: check the output once, run the kernel back to back for
 *       MS milliseconds (default 3000) so the GPU reaches its sustained
 *       clock, then report the median of 20 individually timed launches.
 *       The q3 sweep also writes a q3_thrust row per d: thrust::merge on the
 *       same inputs, checked and timed the same way, as a baseline.
 *       Rows are appended to PATH with a provenance header.
 *
 *   --method single|b2b|both   (q1, q2a, q2b only; default single)
 *       A diagnostic for the gap between this harness and the standalone part2
 *       harness. single is the protocol above. b2b is the standalone protocol:
 *       the same warm-up, then the mean of 200 back-to-back launches inside one
 *       event interval (1000 for q1). both measures both on the same d, the same
 *       buffers and the same GPU session, alternating which one goes first, and
 *       writes the b2b number as an extra row named <q>_b2b. The kernels and the
 *       output check are untouched.
 ******************************************************************************/

#define P4_NO_MAIN
#include "part1_merge_small.cu"
#include "part2_batch_merge_sort.cu"
#include "part3_merge_big.cu"

#include <chrono>
#include <cstring>
#include <string>

/**
 * Key pattern of the generated test data: two sorted int arrays with a chosen key pattern.
 *
 * WIDE is random keys in a wide range for both arrays. DUPS is keys in [0, 3] (heavy
 * duplicates, tests that A wins ties). A_BELOW_B puts every A key below every B key;
 * B_BELOW_A puts every B key below every A key.
 */
enum KeyMode { WIDE = 0, DUPS = 1, A_BELOW_B = 2, B_BELOW_A = 3 };
/// Display names of the KeyMode values, indexed by KeyMode, used in failure messages.
static const char* kModeName[] = {"wide", "dups", "A<B", "B<A"};

/**
 * Fills v[off .. off+len) with random keys in [lo, hi] and sorts that range ascending.
 *
 * @param v    [in,out] Host vector; must hold at least off + len elements.
 * @param off  [in]     First index of the range, >= 0.
 * @param len  [in]     Number of elements in the range, >= 0.
 * @param lo   [in]     Smallest key, inclusive.
 * @param hi   [in]     Largest key, inclusive; must satisfy lo <= hi.
 * @param rng  [in,out] Random engine; its state advances.
 */
static void fillSorted(std::vector<int>& v, size_t off, size_t len, int lo, int hi, std::mt19937& rng) {
    std::uniform_int_distribution<int> dist(lo, hi);
    for (size_t i = 0; i < len; ++i) v[off + i] = dist(rng);
    std::sort(v.begin() + off, v.begin() + off + len);
}

/**
 * Fills N pairs (A_i, B_i) laid out contiguously with stride lenA and lenB.
 *
 * Each A_i and B_i is sorted on its own. The key ranges follow the mode: 2000001 is the
 * lower bound of the shifted array, above the 1,000,000-wide range of the other one.
 *
 * @param A     [out]    Resized to N * lenA; A_i starts at i * lenA.
 * @param B     [out]    Resized to N * lenB; B_i starts at i * lenB.
 * @param N     [in]     Number of pairs, >= 0.
 * @param lenA  [in]     Length of each A_i, >= 0.
 * @param lenB  [in]     Length of each B_i, >= 0.
 * @param m     [in]     Key pattern, see KeyMode.
 * @param rng   [in,out] Random engine; its state advances.
 */
static void makePairs(std::vector<int>& A, std::vector<int>& B, size_t N, int lenA, int lenB,
                      KeyMode m, std::mt19937& rng) {
    A.assign(N * lenA, 0);
    B.assign(N * lenB, 0);
    const int aLo = (m == B_BELOW_A) ? 2000001 : 0, aHi = (m == DUPS) ? 3 : aLo + 1000000;
    const int bLo = (m == A_BELOW_B) ? 2000001 : 0, bHi = (m == DUPS) ? 3 : bLo + 1000000;
    for (size_t i = 0; i < N; ++i) {
        fillSorted(A, i * lenA, lenA, aLo, aHi, rng);
        fillSorted(B, i * lenB, lenB, bLo, bHi, rng);
    }
}

/**
 * Copies a host vector to a new device buffer.
 *
 * @tparam T  Element type; must be trivially copyable.
 * @param h  [in] Host data; may be empty.
 * @return Device pointer the caller must cudaFree; at least one element is allocated even
 *         for an empty vector so the pointer is never null.
 * @warning Exits through testCUDA on a CUDA error.
 */
template <typename T>
static T* toDevice(const std::vector<T>& h) {
    T* d = nullptr;
    testCUDA(cudaMalloc(&d, std::max<size_t>(1, h.size()) * sizeof(T)));
    if (!h.empty()) testCUDA(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

/// Value of every int in a fresh deviceBuffer (-1, all bytes 0xFF), outside the key range.
static const int kSentinel = -1;
/**
 * Allocates a device int buffer filled with kSentinel.
 *
 * Every device buffer starts filled with kSentinel (-1, all bytes 0xFF). Test keys are
 * never negative, so an output slot the kernel failed to write cannot match the reference.
 *
 * @param n  [in] Number of ints, >= 0; at least one is allocated.
 * @return Device pointer the caller must cudaFree.
 * @warning Exits through testCUDA on a CUDA error.
 */
static int* deviceBuffer(size_t n) {
    int* d = nullptr;
    testCUDA(cudaMalloc(&d, std::max<size_t>(1, n) * sizeof(int)));
    testCUDA(cudaMemset(d, 0xFF, std::max<size_t>(1, n) * sizeof(int)));
    return d;
}

/**
 * Copies n ints from a device buffer into a new host vector.
 *
 * @param d  [in] Device pointer to at least n ints.
 * @param n  [in] Number of elements, >= 0 (0 performs no copy).
 * @return Host vector of n ints.
 * @warning Exits through testCUDA on a CUDA error.
 */
static std::vector<int> toHost(const int* d, size_t n) {
    std::vector<int> h(n);
    if (n) testCUDA(cudaMemcpy(h.data(), d, n * sizeof(int), cudaMemcpyDeviceToHost));
    return h;
}

/**
 * Compares got with ref element by element and reports the first mismatch, so a failure
 * names the element that went wrong.
 *
 * @param got   [in] Output under test; must hold at least ref.size() elements.
 * @param ref   [in] CPU reference output.
 * @param what  [in] Label printed with a failure (case name and parameters).
 * @return true if the first ref.size() elements are equal.
 * @note Prints one FAIL line to stdout on a mismatch.
 */
static bool sameAs(const std::vector<int>& got, const std::vector<int>& ref, const char* what) {
    for (size_t i = 0; i < ref.size(); ++i) {
        if (got[i] != ref[i]) {
            printf("FAIL %s: first mismatch at index %zu (got %d, expected %d)\n", what, i, got[i], ref[i]);
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Launchers: the same grid, block and shared-memory choices the part files use
// ---------------------------------------------------------------------------
/**
 * Launches the single-block merge (Q1) with the grid, block and shared memory the part
 * file uses: one block of d threads and d * sizeof(int) bytes of dynamic shared memory.
 *
 * @param dA    [in]  Sorted device array A.
 * @param lenA  [in]  Length of A, >= 0.
 * @param dB    [in]  Sorted device array B.
 * @param lenB  [in]  Length of B, >= 0.
 * @param dM    [out] Device output of lenA + lenB elements.
 * @pre 1 <= lenA + lenB <= 1024, the maximum threads per block.
 * @note Asynchronous; the caller checks cudaGetLastError and synchronizes.
 */
static void launchQ1(const int* dA, int lenA, const int* dB, int lenB, int* dM) {
    const int d = lenA + lenB;
    mergeSmall_k<int><<<1, d, d * sizeof(int)>>>(dA, lenA, dB, lenB, dM);
}

/// Launch shape of a batched kernel: threads per block and number of blocks.
struct BatchGrid { int tpb, blocks; };
/**
 * Computes the launch shape for N pairs of total size d, the same way the part files do.
 *
 * The block holds tpb / d pairs (pairs per block), and the grid is the ceiling of
 * N divided by that, so every pair is covered.
 *
 * @param d  [in] Merged length of one pair, >= 1.
 * @param N  [in] Number of pairs, >= 1.
 * @return Threads per block (from chooseBatchBlockSize) and block count.
 */
static BatchGrid batchGrid(int d, size_t N) {
    const int tpb = chooseBatchBlockSize(d);
    const int ppb = tpb / d;
    return {tpb, (int)((N + ppb - 1) / ppb)};
}

/**
 * Launches the batched small merge (Q2a) over N pairs with batchGrid() and
 * tpb * sizeof(int) bytes of dynamic shared memory.
 *
 * @param dA    [in]  N arrays A_i of lenA ints, contiguous.
 * @param lenA  [in]  Length of each A_i, >= 0.
 * @param dB    [in]  N arrays B_i of lenB ints, contiguous.
 * @param lenB  [in]  Length of each B_i, >= 0.
 * @param dM    [out] N merged arrays of d ints, contiguous.
 * @param d     [in]  lenA + lenB, >= 1.
 * @param N     [in]  Number of pairs, >= 1.
 * @note Asynchronous; the caller checks cudaGetLastError and synchronizes.
 */
static void launchQ2a(const int* dA, int lenA, const int* dB, int lenB, int* dM, int d, int N) {
    const BatchGrid g = batchGrid(d, N);
    mergeSmallBatch_k<int><<<g.blocks, g.tpb, (size_t)g.tpb * sizeof(int)>>>(dA, lenA, dB, lenB, dM, d, N);
}

/**
 * Launches the batched small sort (Q2b) over N arrays with batchGrid() and
 * 2 * tpb * sizeof(int) bytes of dynamic shared memory.
 *
 * @param dIn   [in]  N unsorted arrays of d ints, contiguous.
 * @param dOut  [out] N sorted arrays of d ints, contiguous.
 * @param d     [in]  Length of each array, >= 1.
 * @param N     [in]  Number of arrays, >= 1.
 * @note Asynchronous; the caller checks cudaGetLastError and synchronizes.
 */
static void launchQ2b(const int* dIn, int* dOut, int d, int N) {
    const BatchGrid g = batchGrid(d, N);
    sortSmallBatch_k<int><<<g.blocks, g.tpb, (size_t)2 * g.tpb * sizeof(int)>>>(dIn, dOut, d, N);
}

/// Q3 threads per block Z and elements per thread K, as in runScalingStudy (W = Z * K).
static constexpr int kZ = 256, kK = 5;
/// Q3 launch plan: Stage 2 block count P, chunk size and Stage 1 block count.
struct Q3Plan { int P, chunk, partBlocks; };
/**
 * Builds the Q3 launch plan for a merge of n elements.
 *
 * Q3 uses P = 4 x SM count, the best block count Experiment 1 found on the T4 and L4.
 * The chunk is rounded up to a multiple of 32 elements (128 bytes), and partBlocks covers
 * P + 1 cut points at 128 threads per block.
 *
 * @param n  [in] Total merged length, >= 1.
 * @return The plan for device 0.
 * @warning Exits through testCUDA on a CUDA error.
 */
static Q3Plan q3Plan(int n) {
    int sms = 0;
    testCUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    const int P = 4 * sms;
    const int raw = (n + P - 1) / P;
    return {P, ((raw + 31) / 32) * 32, (P + 1 + 127) / 128};
}

/**
 * Launches Q3 Stage 1 (partitionBig_k) with plan p and 128 threads per block.
 *
 * @param dA    [in]  Sorted device array A.
 * @param lenA  [in]  Length of A, >= 0.
 * @param dB    [in]  Sorted device array B.
 * @param lenB  [in]  Length of B, >= 0.
 * @param dAd   [out] P + 1 cut points into A.
 * @param dBd   [out] P + 1 cut points into B.
 * @param p     [in]  Plan from q3Plan for n = lenA + lenB.
 * @note Asynchronous; the caller checks cudaGetLastError and synchronizes.
 */
static void launchQ3Partition(const int* dA, int lenA, const int* dB, int lenB,
                              int* dAd, int* dBd, const Q3Plan& p) {
    partitionBig_k<int><<<p.partBlocks, 128>>>(dA, lenA, dB, lenB, dAd, dBd, p.P, p.chunk);
}
/**
 * Launches Q3 Stage 2 (mergeBig_k) with P blocks of kZ threads.
 *
 * @param dA   [in]  Sorted device array A.
 * @param dB   [in]  Sorted device array B.
 * @param dM   [out] Device output of lenA + lenB elements.
 * @param dAd  [in]  Cut points into A from launchQ3Partition.
 * @param dBd  [in]  Cut points into B from launchQ3Partition.
 * @param p    [in]  The same plan used for launchQ3Partition.
 * @pre launchQ3Partition has completed on the same stream.
 * @note Asynchronous; the caller checks cudaGetLastError and synchronizes.
 */
static void launchQ3Merge(const int* dA, const int* dB, int* dM, const int* dAd, const int* dBd, const Q3Plan& p) {
    mergeBig_k<int, kZ, kK><<<p.P, kZ>>>(dA, dB, dM, dAd, dBd);
}

// ---------------------------------------------------------------------------
// --verify
// ---------------------------------------------------------------------------
/**
 * Lists the |A| values to test for a merged length d: 0, 1, d/2, d-1 and d.
 *
 * @param d  [in] Merged length, >= 1.
 * @return Sorted |A| values without duplicates, each in [0, d]; |B| is d - |A|.
 */
static std::vector<int> splitsFor(int d) {
    std::vector<int> s = {0, 1, d / 2, d - 1, d};
    std::sort(s.begin(), s.end());
    s.erase(std::unique(s.begin(), s.end()), s.end());
    s.erase(std::remove_if(s.begin(), s.end(), [d](int x) { return x < 0 || x > d; }), s.end());
    return s;
}

/// Running totals of failed cases and of all cases, updated by record().
static int gFail = 0, gCases = 0;
/**
 * Counts one verification case and one failure when it did not pass.
 *
 * @param ok  [in] true if the case matched its CPU reference.
 * @note Updates the globals gCases and gFail.
 */
static void record(bool ok) { ++gCases; if (!ok) ++gFail; }

/**
 * Verifies the single-block merge (Q1) against std::merge.
 *
 * Covers d from 1 to 1024 (including 511 to 513, not powers of two), every split from
 * splitsFor, and all four KeyMode patterns.
 *
 * @param rng  [in,out] Random engine; its state advances.
 * @note Records each case through record(); allocates and frees device buffers per case.
 * @warning Exits through testCUDA on a CUDA error.
 */
static void verifyQ1(std::mt19937& rng) {
    for (int d : {1, 2, 3, 16, 17, 100, 511, 512, 513, 1000, 1024}) {
        for (int lenA : splitsFor(d)) {
            for (int m = 0; m < 4; ++m) {
                const int lenB = d - lenA;
                std::vector<int> A, B;
                makePairs(A, B, 1, lenA, lenB, (KeyMode)m, rng);
                std::vector<int> ref(d);
                std::merge(A.begin(), A.end(), B.begin(), B.end(), ref.begin());
                int *dA = toDevice(A), *dB = toDevice(B), *dM = deviceBuffer(d);
                launchQ1(dA, lenA, dB, lenB, dM);
                testCUDA(cudaGetLastError());
                char what[96];
                snprintf(what, sizeof what, "q1 d=%d nA=%d %s", d, lenA, kModeName[m]);
                record(sameAs(toHost(dM, d), ref, what));
                testCUDA(cudaFree(dA)); testCUDA(cudaFree(dB)); testCUDA(cudaFree(dM));
            }
        }
    }
}

/**
 * Verifies the batched small merge (Q2a) against std::merge, pair by pair.
 *
 * Covers several d, N values that are not multiples of the pairs per block (1001, 37),
 * every split from splitsFor, and all four KeyMode patterns.
 *
 * @param quick  [in]     true for the smaller sizes that compute-sanitizer can run.
 * @param rng    [in,out] Random engine; its state advances.
 * @note Records each case through record(); allocates and frees device buffers per case.
 * @warning Exits through testCUDA on a CUDA error.
 */
static void verifyQ2a(bool quick, std::mt19937& rng) {
    const std::vector<int> ds = quick ? std::vector<int>{1, 17, 512, 513, 1024}
                                      : std::vector<int>{1, 2, 3, 16, 17, 100, 511, 512, 513, 1000, 1024};
    const std::vector<int> Ns = quick ? std::vector<int>{1, 37} : std::vector<int>{1, 1000, 1001};
    for (int d : ds) for (int N : Ns) for (int lenA : splitsFor(d)) for (int m = 0; m < 4; ++m) {
        const int lenB = d - lenA;
        std::vector<int> A, B;
        makePairs(A, B, N, lenA, lenB, (KeyMode)m, rng);
        std::vector<int> ref((size_t)N * d);
        for (int i = 0; i < N; ++i)
            std::merge(A.begin() + (size_t)i * lenA, A.begin() + (size_t)(i + 1) * lenA,
                       B.begin() + (size_t)i * lenB, B.begin() + (size_t)(i + 1) * lenB,
                       ref.begin() + (size_t)i * d);
        int *dA = toDevice(A), *dB = toDevice(B), *dM = deviceBuffer(ref.size());
        launchQ2a(dA, lenA, dB, lenB, dM, d, N);
        testCUDA(cudaGetLastError());
        char what[96];
        snprintf(what, sizeof what, "q2a d=%d N=%d nA=%d %s", d, N, lenA, kModeName[m]);
        record(sameAs(toHost(dM, ref.size()), ref, what));
        testCUDA(cudaFree(dA)); testCUDA(cudaFree(dB)); testCUDA(cudaFree(dM));
    }
}

/**
 * Verifies the grid coverage of the batched small merge (Q2a).
 *
 * Launched with an explicit grid instead of batchGrid(). N = 1001 pairs of d = 16 at 512
 * threads per block is 32 pairs per block, so 32 blocks is the minimum covering grid and
 * must merge every pair. 31 blocks must leave exactly the last 1001 - 31 * 32 = 9 pairs
 * untouched (still kSentinel), which shows the check can fail.
 *
 * @param rng  [in,out] Random engine; its state advances.
 * @note Records two cases through record(); prints a FAIL line for the 31-block case.
 * @warning Exits through testCUDA on a CUDA error.
 */
static void verifyQ2aGrid(std::mt19937& rng) {
    const int d = 16, lenA = 8, lenB = 8, N = 1001, tpb = 512, ppb = tpb / d;
    std::vector<int> A, B;
    makePairs(A, B, N, lenA, lenB, WIDE, rng);
    std::vector<int> ref((size_t)N * d);
    for (int i = 0; i < N; ++i)
        std::merge(A.begin() + (size_t)i * lenA, A.begin() + (size_t)(i + 1) * lenA,
                   B.begin() + (size_t)i * lenB, B.begin() + (size_t)(i + 1) * lenB,
                   ref.begin() + (size_t)i * d);
    int *dA = toDevice(A), *dB = toDevice(B);
    for (int blocks : {32, 31}) {
        int* dM = deviceBuffer(ref.size());
        mergeSmallBatch_k<int><<<blocks, tpb, (size_t)tpb * sizeof(int)>>>(dA, lenA, dB, lenB, dM, d, N);
        testCUDA(cudaGetLastError());
        const std::vector<int> got = toHost(dM, ref.size());
        char what[96];
        if (blocks == 32) {
            snprintf(what, sizeof what, "q2a grid d=%d N=%d blocks=%d (minimum covering)", d, N, blocks);
            record(sameAs(got, ref, what));
        } else {
            const size_t covered = (size_t)blocks * ppb * d;
            const bool headOk = std::equal(got.begin(), got.begin() + covered, ref.begin());
            const bool tailUntouched = std::all_of(got.begin() + covered, got.end(),
                                                   [](int x) { return x == kSentinel; });
            if (!(headOk && tailUntouched))
                printf("FAIL q2a grid d=%d N=%d blocks=%d: covered pairs ok=%d, uncovered pairs untouched=%d\n",
                       d, N, blocks, (int)headOk, (int)tailUntouched);
            record(headOk && tailUntouched);
        }
        testCUDA(cudaFree(dM));
    }
    testCUDA(cudaFree(dA)); testCUDA(cudaFree(dB));
}

/**
 * Verifies the batched small sort (Q2b) against std::sort on each array.
 *
 * Covers several d and N, with wide keys and with keys in [0, 3] (heavy duplicates).
 *
 * @param quick  [in]     true for the smaller sizes that compute-sanitizer can run.
 * @param rng    [in,out] Random engine; its state advances.
 * @note Records each case through record(); allocates and frees device buffers per case.
 * @warning Exits through testCUDA on a CUDA error.
 */
static void verifyQ2b(bool quick, std::mt19937& rng) {
    const std::vector<int> ds = quick ? std::vector<int>{1, 3, 17, 513, 1024}
                                      : std::vector<int>{1, 2, 3, 16, 17, 100, 511, 512, 513, 1000, 1024};
    const std::vector<int> Ns = quick ? std::vector<int>{1, 37} : std::vector<int>{1, 1000, 1001};
    for (int d : ds) for (int N : Ns) for (int m = 0; m < 2; ++m) {
        std::uniform_int_distribution<int> dist(0, m == DUPS ? 3 : 1000000);
        std::vector<int> in((size_t)N * d);
        for (int& x : in) x = dist(rng);
        std::vector<int> ref = in;
        for (int i = 0; i < N; ++i) std::sort(ref.begin() + (size_t)i * d, ref.begin() + (size_t)(i + 1) * d);
        int *dIn = toDevice(in), *dOut = deviceBuffer(in.size());
        launchQ2b(dIn, dOut, d, N);
        testCUDA(cudaGetLastError());
        char what[96];
        snprintf(what, sizeof what, "q2b d=%d N=%d %s", d, N, kModeName[m]);
        record(sameAs(toHost(dOut, in.size()), ref, what));
        testCUDA(cudaFree(dIn)); testCUDA(cudaFree(dOut));
    }
}

/**
 * Runs the two-stage merge (Q3) once on random data and compares it with std::merge.
 *
 * @param lenA  [in]     Length of A, >= 0.
 * @param lenB  [in]     Length of B, >= 0, with lenA + lenB >= 1.
 * @param m     [in]     Key pattern, see KeyMode.
 * @param rng   [in,out] Random engine; its state advances.
 * @return true if the device output equals the CPU reference.
 * @note Allocates and frees its own device buffers; prints a FAIL line on a mismatch.
 * @warning Exits through testCUDA on a CUDA error.
 */
static bool runQ3Once(int lenA, int lenB, KeyMode m, std::mt19937& rng) {
    const int n = lenA + lenB;
    std::vector<int> A, B;
    makePairs(A, B, 1, lenA, lenB, m, rng);
    std::vector<int> ref(n);
    std::merge(A.begin(), A.end(), B.begin(), B.end(), ref.begin());
    const Q3Plan p = q3Plan(n);
    int *dA = toDevice(A), *dB = toDevice(B), *dM = deviceBuffer(n);
    int *dAd = deviceBuffer(p.P + 1), *dBd = deviceBuffer(p.P + 1);
    launchQ3Partition(dA, lenA, dB, lenB, dAd, dBd, p);
    launchQ3Merge(dA, dB, dM, dAd, dBd, p);
    testCUDA(cudaGetLastError());
    char what[96];
    snprintf(what, sizeof what, "q3 d=%d nA=%d %s", n, lenA, kModeName[m]);
    const bool ok = sameAs(toHost(dM, n), ref, what);
    testCUDA(cudaFree(dA)); testCUDA(cudaFree(dB)); testCUDA(cudaFree(dM));
    testCUDA(cudaFree(dAd)); testCUDA(cudaFree(dBd));
    return ok;
}

/**
 * Verifies the two-stage large merge (Q3).
 *
 * Covers d around the window size W = kZ * kK (W-1, W, W+1), a non-aligned 3 * W + 17,
 * and every split and KeyMode. Unless quick, it also runs 2^20, 10000019 and one largest
 * d (see the sizing note inside).
 *
 * @param quick  [in]     true to skip the large sizes.
 * @param rng    [in,out] Random engine; its state advances.
 * @note Records each case through record(); prints the largest d it chose.
 * @warning Exits through testCUDA on a CUDA error.
 */
static void verifyQ3(bool quick, std::mt19937& rng) {
    const int W = kZ * kK;
    std::vector<int> ds = {1, 2, W - 1, W, W + 1, 3 * W + 17, 100003};
    if (!quick) { ds.push_back(1 << 20); ds.push_back(10000019); }
    for (int d : ds) for (int lenA : splitsFor(d)) for (int m = 0; m < 4; ++m)
        record(runQ3Once(lenA, d - lenA, (KeyMode)m, rng));

    if (!quick) {
        // Largest d: 80% of free memory for A, B and M, capped at 2^29 so the host reference fits in Colab RAM.
        size_t freeB = 0, totalB = 0;
        testCUDA(cudaMemGetInfo(&freeB, &totalB));
        size_t d = 1;
        while (d * 2 * 2 * sizeof(int) <= freeB * 8 / 10 && d * 2 <= (size_t)1 << 29) d *= 2;
        printf("largest-d: free %zu MiB, d = %zu\n", freeB >> 20, d);
        record(runQ3Once((int)(d / 2), (int)(d - d / 2), WIDE, rng));
    }
}

/**
 * Runs every verification group and prints a one-line PASS or FAIL summary.
 *
 * @param quick  [in] true to use the smaller sizes (for compute-sanitizer).
 * @param seed   [in] Seed of the random engine, printed so a run can be reproduced.
 * @return 0 if all cases passed, 1 otherwise.
 * @note Reads and writes the global counters gCases and gFail.
 */
static int runVerify(bool quick, unsigned seed) {
    std::mt19937 rng(seed);
    verifyQ1(rng);
    verifyQ2a(quick, rng);
    verifyQ2aGrid(rng);
    verifyQ2b(quick, rng);
    verifyQ3(quick, rng);
    testCUDA(cudaDeviceSynchronize());
    printf("%s: %d of %d cases passed (seed %u%s)\n", gFail ? "FAIL" : "PASS",
           gCases - gFail, gCases, seed, quick ? ", quick" : "");
    return gFail ? 1 : 0;
}

// ---------------------------------------------------------------------------
// --sweep: warm-up to sustained clock, then median of 20 timed launches
// ---------------------------------------------------------------------------
/**
 * Returns the wall-clock time since the Unix epoch.
 *
 * @return Milliseconds since 1970-01-01 UTC, written to the CSV as a row timestamp.
 */
static long long unixMs() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

/**
 * Times one launch at a time and returns the median.
 *
 * Runs launch() back to back for warmupMs so the SM clock settles, then times kReps (20)
 * launches one at a time with CUDA events and returns the median in ms.
 *
 * @tparam F  Callable with no arguments that enqueues one kernel launch (or a sequence).
 * @param launch    [in] The work to time; called warm-up + 20 times.
 * @param warmupMs  [in] Warm-up duration in milliseconds, >= 0.
 * @return Median kernel time in milliseconds (mean of the two middle samples).
 * @note Synchronizes the device; creates and destroys two CUDA events.
 * @warning Exits through testCUDA on a CUDA error.
 */
template <typename F>
static float medianMs(F launch, int warmupMs) {
    constexpr int kReps = 20;
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(warmupMs)) {
        for (int i = 0; i < 10; ++i) launch();
        testCUDA(cudaDeviceSynchronize());
    }
    cudaEvent_t e0, e1;
    testCUDA(cudaEventCreate(&e0));
    testCUDA(cudaEventCreate(&e1));
    std::vector<float> t(kReps);
    for (float& x : t) {
        testCUDA(cudaEventRecord(e0));
        launch();
        testCUDA(cudaEventRecord(e1));
        testCUDA(cudaEventSynchronize(e1));
        testCUDA(cudaEventElapsedTime(&x, e0, e1));
    }
    testCUDA(cudaGetLastError());
    testCUDA(cudaEventDestroy(e0));
    testCUDA(cudaEventDestroy(e1));
    std::sort(t.begin(), t.end());
    return 0.5f * (t[kReps / 2 - 1] + t[kReps / 2]);
}

/// Timing protocol chosen by --method: single-launch median, back-to-back mean, or both.
enum Method { SINGLE, B2B, BOTH };
/// Protocol selected on the command line; read by timeWith and openCsv.
static Method gMethod = SINGLE;

/**
 * Times back-to-back launches and returns the mean per launch.
 *
 * This is the standalone part1/part2 protocol: warm up like medianMs, then time `iters`
 * launches issued back to back inside one event interval and return the mean per launch.
 *
 * @tparam F  Callable with no arguments that enqueues one kernel launch (or a sequence).
 * @param launch    [in] The work to time.
 * @param warmupMs  [in] Warm-up duration in milliseconds, >= 0.
 * @param iters     [in] Launches inside the timed interval, >= 1.
 * @return Mean time per launch in milliseconds.
 * @note Synchronizes the device; creates and destroys two CUDA events.
 * @warning Exits through testCUDA on a CUDA error.
 */
template <typename F>
static float meanBackToBackMs(F launch, int warmupMs, int iters) {
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(warmupMs)) {
        for (int i = 0; i < 10; ++i) launch();
        testCUDA(cudaDeviceSynchronize());
    }
    cudaEvent_t e0, e1;
    testCUDA(cudaEventCreate(&e0));
    testCUDA(cudaEventCreate(&e1));
    testCUDA(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i) launch();
    testCUDA(cudaEventRecord(e1));
    testCUDA(cudaEventSynchronize(e1));
    testCUDA(cudaGetLastError());
    float total = 0.0f;
    testCUDA(cudaEventElapsedTime(&total, e0, e1));
    testCUDA(cudaEventDestroy(e0));
    testCUDA(cudaEventDestroy(e1));
    return total / iters;
}

/**
 * Times a launch with the protocol in gMethod.
 *
 * Returns the value for the main row and sets msB2B (-1 when not measured).
 * single: median of 20 (unchanged default). b2b: the main row holds the b2b mean.
 * both: main row is the single-launch median, msB2B the b2b mean; b2bFirst flips the order.
 *
 * @tparam F  Callable with no arguments that enqueues one kernel launch (or a sequence).
 * @param launch     [in]  The work to time.
 * @param warmupMs   [in]  Warm-up duration in milliseconds, >= 0.
 * @param b2bIters   [in]  Launches per interval for the back-to-back protocol, >= 1.
 * @param b2bFirst   [in]  With BOTH, true to measure the back-to-back mean first.
 * @param msB2B      [out] Back-to-back mean in ms, or -1 when it was not measured.
 * @return Time for the main CSV row, in milliseconds.
 * @note Reads the global gMethod.
 */
template <typename F>
static float timeWith(F launch, int warmupMs, int b2bIters, bool b2bFirst, float& msB2B) {
    msB2B = -1.0f;
    if (gMethod == SINGLE) return medianMs(launch, warmupMs);
    if (gMethod == B2B) return meanBackToBackMs(launch, warmupMs, b2bIters);
    float single;
    if (b2bFirst) {
        msB2B = meanBackToBackMs(launch, warmupMs, b2bIters);
        single = medianMs(launch, warmupMs);
    } else {
        single = medianMs(launch, warmupMs);
        msB2B = meanBackToBackMs(launch, warmupMs, b2bIters);
    }
    return single;
}

/**
 * Opens a results CSV for appending and writes the provenance header on a new file.
 *
 * The header holds the GPU name, compute capability, CUDA runtime and driver versions,
 * the timing method, and the column names.
 *
 * @param path  [in] CSV path; created if absent, appended to otherwise.
 * @return Open stream the caller must fclose.
 * @note Reads gMethod to choose the method line.
 * @warning Calls exit(EXIT_FAILURE) if the file cannot be opened.
 */
static FILE* openCsv(const char* path) {
    FILE* probe = fopen(path, "r");
    const bool fresh = (probe == nullptr);
    if (probe) fclose(probe);
    FILE* f = fopen(path, "a");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(EXIT_FAILURE); }
    if (fresh) {
        cudaDeviceProp prop;
        testCUDA(cudaGetDeviceProperties(&prop, 0));
        int drv = 0;
        testCUDA(cudaDriverGetVersion(&drv));
        fprintf(f, "# GPU: %s (sm_%d%d), CUDA runtime %d, driver API %d\n",
                prop.name, prop.major, prop.minor, CUDART_VERSION, drv);
        if (gMethod == SINGLE)
            fprintf(f, "# method: per d, back-to-back warm-up, then median of 20 launches, kernel time only\n");
        else if (gMethod == B2B)
            fprintf(f, "# method: per d, back-to-back warm-up, then MEAN of back-to-back launches in one event interval (200; 1000 for q1), kernel time only\n");
        else
            fprintf(f, "# method: both. Rows named <q>: median of 20 single launches. Rows named <q>_b2b: mean of back-to-back launches in one event interval (200; 1000 for q1). Same d, same buffers, same session, order alternates by d, kernel time only\n");
        fprintf(f, "question,d,N,nA,tpb,blocks,median_ms,ns_per_elem,warmup_ms,unix_ms,correct\n");
    }
    return f;
}

/**
 * Appends one result row to the CSV, flushes it, and echoes it to stdout.
 *
 * @param f         [out] Open CSV stream.
 * @param q         [in]  Row name (question label, e.g. "q3" or "q3_thrust").
 * @param d         [in]  Merged length of one pair or array, >= 1.
 * @param N         [in]  Number of pairs or arrays, >= 1.
 * @param nA        [in]  |A| of each pair, or 0 where it does not apply.
 * @param tpb       [in]  Threads per block used, or 0 if not applicable.
 * @param blocks    [in]  Blocks used, or 0 if not applicable.
 * @param ms        [in]  Measured time in milliseconds.
 * @param warmupMs  [in]  Warm-up duration used, in milliseconds.
 * @param ok        [in]  Whether the output matched the CPU reference.
 * @note The ns_per_elem column is ms * 1e6 / (d * N).
 */
static void writeRow(FILE* f, const char* q, size_t d, size_t N, size_t nA, int tpb, int blocks,
                     float ms, int warmupMs, bool ok) {
    const double nsPerElem = ms * 1e6 / ((double)d * N);
    fprintf(f, "%s,%zu,%zu,%zu,%d,%d,%.6f,%.4f,%d,%lld,%d\n",
            q, d, N, nA, tpb, blocks, ms, nsPerElem, warmupMs, unixMs(), ok ? 1 : 0);
    fflush(f);
    printf("%s d=%zu N=%zu median %.4f ms, %.4f ns/elem%s\n", q, d, N, ms, nsPerElem, ok ? "" : "  WRONG OUTPUT");
}

/**
 * Sizes d swept for the small kernels q1, q2a and q2b.
 *
 * @return Fixed list from 2 to 1024, including non-powers of two (100, 513, 768, 1000).
 */
static std::vector<size_t> smallDs() { return {2, 4, 8, 16, 32, 64, 100, 128, 256, 512, 513, 768, 1000, 1024}; }

/**
 * Sizes d swept for the large merge q3.
 *
 * @return Ascending powers of two from 2^16 to 2^29, plus 10,000,000 and 100,000,000.
 */
static std::vector<size_t> largeDs() {
    std::vector<size_t> ds;
    for (size_t d = (size_t)1 << 16; d <= (size_t)1 << 29; d *= 2) ds.push_back(d);
    ds.push_back(10000000);
    ds.push_back(100000000);
    std::sort(ds.begin(), ds.end());
    return ds;
}

/**
 * Runs a timed sweep of one kernel over its list of sizes and appends rows to a CSV.
 *
 * For each d it checks the output once against the CPU reference, times the kernel with
 * timeWith (q3 uses medianMs on partition + merge together), and writes a row. The q3
 * sweep also writes a q3_thrust row, and --method both writes an extra <q>_b2b row.
 *
 * @param q         [in] Kernel to sweep: "q1", "q2a", "q2b" or "q3".
 * @param N         [in] Pairs or arrays per launch (forced to 1 for q1 and q3).
 * @param reverse   [in] true to sweep the sizes from largest to smallest.
 * @param warmupMs  [in] Warm-up duration per measurement, in milliseconds.
 * @param csv       [in] CSV path, appended to.
 * @param seed      [in] Seed of the random engine.
 * @return 0 if every output matched the CPU reference, 1 otherwise.
 * @note Allocates and frees device buffers per size; prints one line per row.
 * @warning Exits through testCUDA on a CUDA error, or if the CSV cannot be opened.
 */
static int runSweep(const std::string& q, size_t N, bool reverse, int warmupMs, const char* csv, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<size_t> ds = (q == "q3") ? largeDs() : smallDs();
    if (q == "q1" || q == "q3") N = 1;  // one array pair; --n only applies to the batched q2a/q2b
    if (reverse) std::reverse(ds.begin(), ds.end());
    FILE* f = openCsv(csv);
    bool allOk = true;

    size_t dIndex = 0;
    for (size_t d : ds) {
        const int lenA = (int)(d / 2), lenB = (int)(d - d / 2);
        bool ok = true;
        float ms = 0.0f, msB2B = -1.0f;
        int tpb = 0, blocks = 0;
        const bool b2bFirst = (dIndex++ % 2) == 1;  // alternate the order of the two protocols
        const int b2bIters = (q == "q1") ? 1000 : 200;

        if (q == "q2b") {
            std::uniform_int_distribution<int> dist(0, 1000000);
            std::vector<int> in(N * d);
            for (int& x : in) x = dist(rng);
            std::vector<int> ref = in;
            for (size_t i = 0; i < N; ++i) std::sort(ref.begin() + i * d, ref.begin() + (i + 1) * d);
            int *dIn = toDevice(in), *dOut = deviceBuffer(in.size());
            launchQ2b(dIn, dOut, (int)d, (int)N);
            ok = sameAs(toHost(dOut, in.size()), ref, "q2b sweep");
            ms = timeWith([&] { launchQ2b(dIn, dOut, (int)d, (int)N); }, warmupMs, b2bIters, b2bFirst, msB2B);
            const BatchGrid g = batchGrid((int)d, N);
            tpb = g.tpb; blocks = g.blocks;
            testCUDA(cudaFree(dIn)); testCUDA(cudaFree(dOut));
        } else {
            std::vector<int> A, B;
            makePairs(A, B, N, lenA, lenB, WIDE, rng);
            std::vector<int> ref(N * d);
            for (size_t i = 0; i < N; ++i)
                std::merge(A.begin() + i * lenA, A.begin() + (i + 1) * lenA,
                           B.begin() + i * lenB, B.begin() + (i + 1) * lenB, ref.begin() + i * d);
            int *dA = toDevice(A), *dB = toDevice(B), *dM = deviceBuffer(ref.size());
            if (q == "q1") {
                launchQ1(dA, lenA, dB, lenB, dM);
                ok = sameAs(toHost(dM, d), ref, "q1 sweep");
                ms = timeWith([&] { launchQ1(dA, lenA, dB, lenB, dM); }, warmupMs, b2bIters, b2bFirst, msB2B);
                tpb = (int)d; blocks = 1;
            } else if (q == "q2a") {
                launchQ2a(dA, lenA, dB, lenB, dM, (int)d, (int)N);
                ok = sameAs(toHost(dM, ref.size()), ref, "q2a sweep");
                ms = timeWith([&] { launchQ2a(dA, lenA, dB, lenB, dM, (int)d, (int)N); }, warmupMs, b2bIters, b2bFirst, msB2B);
                const BatchGrid g = batchGrid((int)d, N);
                tpb = g.tpb; blocks = g.blocks;
            } else {
                const Q3Plan p = q3Plan((int)d);
                int *dAd = deviceBuffer(p.P + 1), *dBd = deviceBuffer(p.P + 1);
                auto both = [&] {
                    launchQ3Partition(dA, lenA, dB, lenB, dAd, dBd, p);
                    launchQ3Merge(dA, dB, dM, dAd, dBd, p);
                };
                both();
                ok = sameAs(toHost(dM, d), ref, "q3 sweep");
                ms = medianMs(both, warmupMs);  // partition + merge, as one total
                tpb = kZ; blocks = p.P;
                testCUDA(cudaFree(dAd)); testCUDA(cudaFree(dBd));

                // Baseline: thrust::merge on the same inputs, timed the same way (warm-up, median of 20).
                // The output buffer is refilled with kSentinel first, so a stale Merge Path result cannot pass the check.
                auto thrustMerge = [&] {
                    thrust::merge(thrust::device_ptr<int>(dA), thrust::device_ptr<int>(dA) + lenA,
                                  thrust::device_ptr<int>(dB), thrust::device_ptr<int>(dB) + lenB,
                                  thrust::device_ptr<int>(dM));
                };
                testCUDA(cudaMemset(dM, 0xFF, d * sizeof(int)));
                thrustMerge();
                testCUDA(cudaDeviceSynchronize());
                const bool okThrust = sameAs(toHost(dM, d), ref, "q3 thrust sweep");
                const float msThrust = medianMs(thrustMerge, warmupMs);
                allOk &= okThrust;
                writeRow(f, "q3_thrust", d, N, (size_t)lenA, 0, 0, msThrust, warmupMs, okThrust);
            }
            testCUDA(cudaFree(dA)); testCUDA(cudaFree(dB)); testCUDA(cudaFree(dM));
        }
        allOk &= ok;
        writeRow(f, q.c_str(), d, N, (q == "q2b") ? 0 : (size_t)lenA, tpb, blocks, ms, warmupMs, ok);
        if (msB2B >= 0.0f)  // --method both: the same d, buffers and session, timed the standalone way
            writeRow(f, (q + "_b2b").c_str(), d, N, (q == "q2b") ? 0 : (size_t)lenA, tpb, blocks, msB2B, warmupMs, ok);
    }
    fclose(f);
    return allOk ? 0 : 1;
}

/**
 * Parses the command line and runs --verify or --sweep.
 *
 * Options are listed in the file header; --seed and --method are described there too.
 *
 * @param argc  [in] Argument count.
 * @param argv  [in] Arguments; an unknown option prints a usage line.
 * @return 0 on success, 1 if any output was wrong, 2 on a usage error or nothing to do.
 * @note Prints the GPU name; defaults are --n 50000, --warmup-ms 3000, --csv sweep.csv.
 */
int main(int argc, char** argv) {
    bool verify = false, quick = false, reverse = false;
    std::string sweep;
    size_t N = 50000;
    int warmupMs = 3000;
    unsigned seed = 20261207;
    const char* csv = "sweep.csv";

    for (int a = 1; a < argc; ++a) {
        if (!strcmp(argv[a], "--verify")) verify = true;
        else if (!strcmp(argv[a], "--quick")) quick = true;
        else if (!strcmp(argv[a], "--reverse")) reverse = true;
        else if (!strcmp(argv[a], "--sweep") && a + 1 < argc) sweep = argv[++a];
        else if (!strcmp(argv[a], "--n") && a + 1 < argc) N = strtoull(argv[++a], nullptr, 10);
        else if (!strcmp(argv[a], "--warmup-ms") && a + 1 < argc) warmupMs = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--csv") && a + 1 < argc) csv = argv[++a];
        else if (!strcmp(argv[a], "--seed") && a + 1 < argc) seed = (unsigned)strtoul(argv[++a], nullptr, 10);
        else if (!strcmp(argv[a], "--method") && a + 1 < argc) {
            const char* m = argv[++a];
            if (!strcmp(m, "single")) gMethod = SINGLE;
            else if (!strcmp(m, "b2b")) gMethod = B2B;
            else if (!strcmp(m, "both")) gMethod = BOTH;
            else { fprintf(stderr, "--method takes single, b2b or both\n"); return 2; }
        }
        else {
            fprintf(stderr, "usage: %s --verify [--quick] | --sweep q1|q2a|q2b|q3 [--n N] [--reverse] "
                            "[--warmup-ms MS] [--csv PATH] [--seed S] [--method single|b2b|both]\n", argv[0]);
            return 2;
        }
    }

    cudaDeviceProp prop;
    testCUDA(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    if (verify) return runVerify(quick, seed);
    if (sweep == "q1" || sweep == "q2a" || sweep == "q2b" || sweep == "q3")
        return runSweep(sweep, N, reverse, warmupMs, csv, seed);
    fprintf(stderr, "nothing to do: pass --verify or --sweep q1|q2a|q2b|q3\n");
    return 2;
}
