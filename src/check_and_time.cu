/******************************************************************************
 * Project 4 — Verification and timing harness for the kernels in
 * part1_merge_small.cu, part2_batch_merge_sort.cu and part3_merge_big.cu.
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

// ---------------------------------------------------------------------------
// Test data: two sorted int arrays with a chosen key pattern
// ---------------------------------------------------------------------------
enum KeyMode { WIDE = 0, DUPS = 1, A_BELOW_B = 2, B_BELOW_A = 3 };
static const char* kModeName[] = {"wide", "dups", "A<B", "B<A"};

static void fillSorted(std::vector<int>& v, size_t off, size_t len, int lo, int hi, std::mt19937& rng) {
    std::uniform_int_distribution<int> dist(lo, hi);
    for (size_t i = 0; i < len; ++i) v[off + i] = dist(rng);
    std::sort(v.begin() + off, v.begin() + off + len);
}

// Fills N pairs (A_i, B_i) laid out contiguously with stride lenA and lenB.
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

template <typename T>
static T* toDevice(const std::vector<T>& h) {
    T* d = nullptr;
    testCUDA(cudaMalloc(&d, std::max<size_t>(1, h.size()) * sizeof(T)));
    if (!h.empty()) testCUDA(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

// Every device buffer starts filled with kSentinel (-1, all bytes 0xFF). Test keys are
// never negative, so an output slot the kernel failed to write cannot match the reference.
static const int kSentinel = -1;
static int* deviceBuffer(size_t n) {
    int* d = nullptr;
    testCUDA(cudaMalloc(&d, std::max<size_t>(1, n) * sizeof(int)));
    testCUDA(cudaMemset(d, 0xFF, std::max<size_t>(1, n) * sizeof(int)));
    return d;
}

static std::vector<int> toHost(const int* d, size_t n) {
    std::vector<int> h(n);
    if (n) testCUDA(cudaMemcpy(h.data(), d, n * sizeof(int), cudaMemcpyDeviceToHost));
    return h;
}

// Reports the first mismatch, so a failure names the element that went wrong.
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
static void launchQ1(const int* dA, int lenA, const int* dB, int lenB, int* dM) {
    const int d = lenA + lenB;
    mergeSmall_k<int><<<1, d, d * sizeof(int)>>>(dA, lenA, dB, lenB, dM);
}

struct BatchGrid { int tpb, blocks; };
static BatchGrid batchGrid(int d, size_t N) {
    const int tpb = chooseBatchBlockSize(d);
    const int ppb = tpb / d;
    return {tpb, (int)((N + ppb - 1) / ppb)};
}

static void launchQ2a(const int* dA, int lenA, const int* dB, int lenB, int* dM, int d, int N) {
    const BatchGrid g = batchGrid(d, N);
    mergeSmallBatch_k<int><<<g.blocks, g.tpb, (size_t)g.tpb * sizeof(int)>>>(dA, lenA, dB, lenB, dM, d, N);
}

static void launchQ2b(const int* dIn, int* dOut, int d, int N) {
    const BatchGrid g = batchGrid(d, N);
    sortSmallBatch_k<int><<<g.blocks, g.tpb, (size_t)2 * g.tpb * sizeof(int)>>>(dIn, dOut, d, N);
}

// Q3 uses P = 4 x SM count, the best block count Experiment 1 found on the T4 and L4.
static constexpr int kZ = 256, kK = 5;
struct Q3Plan { int P, chunk, partBlocks; };
static Q3Plan q3Plan(int n) {
    int sms = 0;
    testCUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    const int P = 4 * sms;
    const int raw = (n + P - 1) / P;
    return {P, ((raw + 31) / 32) * 32, (P + 1 + 127) / 128};
}

static void launchQ3Partition(const int* dA, int lenA, const int* dB, int lenB,
                              int* dAd, int* dBd, const Q3Plan& p) {
    partitionBig_k<int><<<p.partBlocks, 128>>>(dA, lenA, dB, lenB, dAd, dBd, p.P, p.chunk);
}
static void launchQ3Merge(const int* dA, const int* dB, int* dM, const int* dAd, const int* dBd, const Q3Plan& p) {
    mergeBig_k<int, kZ, kK><<<p.P, kZ>>>(dA, dB, dM, dAd, dBd);
}

// ---------------------------------------------------------------------------
// --verify
// ---------------------------------------------------------------------------
static std::vector<int> splitsFor(int d) {
    std::vector<int> s = {0, 1, d / 2, d - 1, d};
    std::sort(s.begin(), s.end());
    s.erase(std::unique(s.begin(), s.end()), s.end());
    s.erase(std::remove_if(s.begin(), s.end(), [d](int x) { return x < 0 || x > d; }), s.end());
    return s;
}

static int gFail = 0, gCases = 0;
static void record(bool ok) { ++gCases; if (!ok) ++gFail; }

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

// Grid coverage, launched with an explicit grid instead of batchGrid(). N = 1001 pairs of
// d = 16 at 512 threads per block is 32 pairs per block, so 32 blocks is the minimum
// covering grid and must merge every pair. 31 blocks must leave exactly the last
// 1001 - 31 * 32 = 9 pairs untouched (still kSentinel), which shows the check can fail.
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
static long long unixMs() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

// Runs launch() back to back for warmupMs so the SM clock settles, then times
// kReps launches one at a time with CUDA events and returns the median in ms.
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

enum Method { SINGLE, B2B, BOTH };
static Method gMethod = SINGLE;

// The standalone part1/part2 protocol: warm up like medianMs, then time `iters`
// launches issued back to back inside one event interval and return the mean per launch.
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

// Returns the value for the main row and sets msB2B (-1 when not measured).
// single: median of 20 (unchanged default). b2b: the main row holds the b2b mean.
// both: main row is the single-launch median, msB2B the b2b mean; b2bFirst flips the order.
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

static void writeRow(FILE* f, const char* q, size_t d, size_t N, size_t nA, int tpb, int blocks,
                     float ms, int warmupMs, bool ok) {
    const double nsPerElem = ms * 1e6 / ((double)d * N);
    fprintf(f, "%s,%zu,%zu,%zu,%d,%d,%.6f,%.4f,%d,%lld,%d\n",
            q, d, N, nA, tpb, blocks, ms, nsPerElem, warmupMs, unixMs(), ok ? 1 : 0);
    fflush(f);
    printf("%s d=%zu N=%zu median %.4f ms, %.4f ns/elem%s\n", q, d, N, ms, nsPerElem, ok ? "" : "  WRONG OUTPUT");
}

static std::vector<size_t> smallDs() { return {2, 4, 8, 16, 32, 64, 100, 128, 256, 512, 513, 768, 1000, 1024}; }

static std::vector<size_t> largeDs() {
    std::vector<size_t> ds;
    for (size_t d = (size_t)1 << 16; d <= (size_t)1 << 29; d *= 2) ds.push_back(d);
    ds.push_back(10000000);
    ds.push_back(100000000);
    std::sort(ds.begin(), ds.end());
    return ds;
}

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
