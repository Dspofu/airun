// The products of wide.cu, for the dispatch in matmul.cu.
#pragma once
#include "airun.cuh"

#define Q6K_MATS 4
struct Q6kMats {
    const uint8_t* w[Q6K_MATS];
    float* y[Q6K_MATS];
    int rows[Q6K_MATS];
    int stride[Q6K_MATS];  // floats from one token's results to the next's
    int run[Q6K_MATS];     // rows in a row, each run followed by as many of another matrix's; 0: all of them
    int first[Q6K_MATS];   // each matrix's first block
    int count;
};

// y = w . x for each of mats' matrices of width k against n_tokens (1..8)
// quantized rows. The caller checked every matrix with q6k_wide_ok.
void launch_q6k_wide(Q6kMats& mats, const void* xq, int k, int n_tokens, uint64_t row_bytes, cudaStream_t stream);

// Whether launch_bf16_wide takes a BF16 matrix, and the launch.
bool bf16_wide_ok(const void* w, const void* x, int k, int n_rows, int n_tokens, uint64_t row_bytes);
void launch_bf16_wide(const void* w, const void* x, void* y, int k, int n_rows, int n_tokens, cudaStream_t stream);
