// How a sparse attention's pooled keys lie in memory (qsa.cu, qsa_share.cu).
#pragma once

#include "airun.cuh"

// Runs of QSA_RUN blocks, [run][dim / 8][block][8]: a 128-byte row of a run is,
// lane for lane, a B fragment of the tensor cores' K^T, so a warp scores a run
// straight from the cache.
#define QSA_RUN 8

// Dimension i of block b's pooled key.
template <class T>
__device__ __forceinline__ T* qsa_key_at(T* pooled, int b, int dim, int i) {
    return pooled + (size_t)(b / QSA_RUN) * QSA_RUN * dim + (size_t)(i / 8) * 8 * QSA_RUN + (b % QSA_RUN) * 8 + i % 8;
}
