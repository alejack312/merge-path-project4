/**
 * @file q3_merge_tile.cuh
 * @brief Q3 merge stage: mergeLarge_k, one block per tile of Q3_TILE outputs (owner: Alejandro).
 *
 * Input contract: aSplit[] from partition_k (common/q3_split.cuh). Entry b says
 * where tile b starts in A; the start in B follows from the tile's diagonal.
 *
 * Why a tile fits in one T-sized shared buffer: Merge Path cuts the output into
 * consecutive pieces of exactly T = Q3_TILE elements (the last may be shorter).
 * The T outputs of tile b come from a slice of A and a slice of B whose lengths
 * are unknown in advance but always sum to T. So the block can stage both
 * slices, A slice first then B slice, in a single buffer of T ints.
 *
 * Why this is faster than searching global memory: after the coalesced load,
 * every thread's diagonal search (log2 T probes, scattered) hits shared memory
 * instead of DRAM. Global memory is read once per element, written once per
 * element, both in contiguous runs.
 */
#pragma once

#include "q3_split.cuh"

/**
 * @brief Merges tile blockIdx.x of merge(A, B) into out.
 *
 * Launch: grid = q3_num_tiles(nA, nB) blocks, block = Q3_TILE threads.
 * Thread t of block b writes out[q3_tile_diag(b) + t] if that index exists.
 *
 * @param A       Sorted first input, nA elements (device).
 * @param nA      Length of A (64-bit: arrays may exceed 2^31 elements).
 * @param B       Sorted second input, nB elements (device).
 * @param nB      Length of B.
 * @param aSplit  q3_num_tiles(nA, nB) + 1 split points from partition_k (device).
 * @param out     Output, nA + nB elements (device).
 */
__global__ void mergeLarge_k(const int* A, size_t nA, const int* B, size_t nB,
                             const split_t* aSplit, int* out)
{
    __shared__ int sh[Q3_TILE];

    // Tile bounds, all 64-bit: global offsets can pass 2^32.
    const size_t b = blockIdx.x;
    const size_t a0 = aSplit[b], a1 = aSplit[b + 1];
    const size_t diag0 = q3_tile_diag(b, nA, nB), diag1 = q3_tile_diag(b + 1, nA, nB);
    const size_t b0 = diag0 - a0, b1 = diag1 - a1;

    // Slice lengths fit in int: lenA + lenB = diag1 - diag0 <= Q3_TILE.
    const int lenA = int(a1 - a0), lenB = int(b1 - b0);
    const int tileN = lenA + lenB;

    // Coalesced stage-in: consecutive threads read consecutive addresses,
    // first the A slice, then the B slice, packed into sh[0 .. tileN).
    for (int i = threadIdx.x; i < tileN; i += blockDim.x)
        sh[i] = (i < lenA) ? A[a0 + i] : B[b0 + (i - lenA)];

    // Every thread reaches this barrier: no early return above it.
    __syncthreads();

    // Last tile may be partial; inactive threads simply skip the write.
    const int t = threadIdx.x;
    if (t < tileN)
        out[diag0 + t] = merge_path_element(sh, size_t(lenA), sh + lenA, size_t(lenB), size_t(t));
}
