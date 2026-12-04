#pragma once

#include <cstddef>
#include "merge_path.cuh"

//merge_batch_element answers: "In the merged output of pair i, what values sits
// at slot tidx?"

/** @brief Given a pair i, the diagonal tidx, and the flat buffers, it returns 
* the output element by calling merge_path_element from merge_path.cuh

* @param flat_buffers All pairs, back to back.
* @param d Size of each pair (= size of each merged output)
* @param nA Array of A lengths, one per pair.
* @param i The pair index.
* @param tidx Which output slot, 0 ... d-1
* @return The value that belongs at output slot tidx of pair i.
*/
template <typename T>
MP_HD T merge_batch_element(
    const T* flat_buffers,
    size_t d,
    const size_t* nA,
    size_t i,
    size_t tidx) {

    const size_t lenA = nA[i];

    const T* A = flat_buffers + i * d; // 1. jump to pair i; A_i is at the front
    const T* B = A + lenA; // 2. B_i starts after A_i
    const size_t nB = d - lenA; // 3. B_i has the remaining slots

    return merge_path_element(A, lenA, B, nB, tidx);
}

/**
 * @brief Pairs handled by one block: as many whole pairs of size d as fit in 1024 threads.
 * @param d Size of each pair (1 <= d <= 1024).
 * @return  1024 / d, rounded down.
 */
MP_HD size_t batch_ppb(size_t d) { return 1024 / d; }

/**
 * @brief Threads per block: ppb pairs times d threads each (= 1024 only when d divides 1024).
 * @param d Size of each pair (1 <= d <= 1024).
 * @return  (1024 / d) * d.
 */
MP_HD size_t batch_tpb(size_t d) { return batch_ppb(d) * d; }
