/**
 * @file q3_split.cuh
 * @brief The aSplit[] contract between partition_k (Koshik) and mergeLarge_k (Alejandro).
 *
 * aSplit has q3_num_tiles(nA, nB) + 1 entries of split_t. Entry b is the A-index
 * where tile b starts: aSplit[b] = diag_search(A, nA, B, nB, q3_tile_diag(b, nA, nB)).
 * The B-index is derived, b_b = q3_tile_diag(b) - aSplit[b]. The last entry is nA.
 * Tile b produces outputs [q3_tile_diag(b), q3_tile_diag(b + 1)).
 *
 * DRAFT: rows 1, 2, 3, 5 and 6 of 04-INTERFACE.md use the 04-01 working
 * assumptions until both owners sign off. Changing the contract means changing
 * only this file.
 */
#pragma once

#include <cstddef>

#include "merge_path.cuh"

/// Element type of aSplit[] (row 3): 64-bit so offsets beyond 2^32 work (LM-02).
using split_t = size_t;

/// Outputs per tile = threads per block of mergeLarge_k (row 5).
constexpr int Q3_TILE = 1024;

/**
 * @brief Number of tiles for a merge of nA + nB elements (ceil division).
 * @return ceil((nA + nB) / Q3_TILE); aSplit[] then holds this value + 1 entries.
 */
MP_HD size_t q3_num_tiles(size_t nA, size_t nB)
{
    return (nA + nB + Q3_TILE - 1) / Q3_TILE;
}

/**
 * @brief Diagonal searched for entry b of aSplit[] (row 6).
 * @return min(b * Q3_TILE, nA + nB), so the last entry searches the end of the merge.
 */
MP_HD size_t q3_tile_diag(size_t b, size_t nA, size_t nB)
{
    size_t diag = b * static_cast<size_t>(Q3_TILE);
    return diag < nA + nB ? diag : nA + nB;
}
