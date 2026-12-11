// LayerNorm forward: per-row (rows = B*T) over C channels, affine
// weight/bias.


#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"
#include "warp_reduce.cuh"

__global__ static void layernorm_forward_kernel(float* out, const float* inp,
                                           const float* weight, const float* bias,
                                           int rows, int C, float eps) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) { 
        const float* x = inp + static_cast<std::size_t>(r) * C;
        float* y = out + static_cast<std::size_t>(r) * C;
        float mean = 0.0f;
        for (int c = 0; c < C; c++) mean += x[c];
        mean /= static_cast<float>(C);
        float var = 0.0f;
        for (int c = 0; c < C; c++) {
            float d = x[c] - mean;
            var += d * d;
        }
        var /= static_cast<float>(C);
        float rstd = 1.0f / sqrtf(var + eps);
        for (int c = 0; c < C; c++) {
            y[c] = (x[c] - mean) * rstd * weight[c] + bias[c];
        }
    }
                                            
}



// ---------------------------------------------------------------------------
// LayerNorm v2: one WARP per row, row kept in registers.
//
// Profiling of v1 (RTX 5070, B=8, T=128 -> rows = 1024, C = 256) showed:
//  - grid far too small: 1024 rows / 128 threads = 8 blocks for 48 SMs
//    (Waves Per SM 0.01, achieved occupancy 8.3%, SMs active ~16% of the time);
//  - uncoalesced accesses: the 32 threads of a warp read 32 different rows,
//    C floats apart, saturating L1 (L1/TEX throughput 84% vs 1.3% compute);
//  - each row read three times (mean, variance, normalize).
// v2:
//  - a warp (32 lanes) cooperates on one row; 8 warps (rows) per 256-thread
//    block -> 128 blocks, so every SM gets work;
//  - lane l handles columns l, l+32, l+64, ...: at each step the warp reads 32
//    consecutive floats (128 B) -> coalesced loads and stores;
//  - each lane keeps its C/32 values (8 for C = 256) in registers, so the row
//    is read from global memory ONCE (thread coarsening, Lecture 10-12);
//  - mean and variance are warp-shuffle reductions: no shared memory and no
//    __syncthreads().
// Requires C % 32 == 0 and C <= 32 * LN_V2_MAX_PER_LANE.
// ---------------------------------------------------------------------------
#define LN_V2_BLOCK 256          // 8 warps -> 8 rows per block
#define LN_V2_MAX_PER_LANE 8     // registers per lane for the row: supports C <= 256

__global__ static void layernorm_forward_kernel_v2(float* out, const float* inp,
                                                   const float* weight, const float* bias,
                                                   int rows, int C, float eps) {
    const int warps_per_block = blockDim.x / WARP_SIZE;
    const int row = blockIdx.x * warps_per_block + threadIdx.x / WARP_SIZE;  // one warp per row
    const int lane = threadIdx.x % WARP_SIZE;
    if (row >= rows) return;      // the whole warp leaves together (shuffles stay safe)

    const float* x = inp + static_cast<std::size_t>(row) * C;
    float* y = out + static_cast<std::size_t>(row) * C;
    const int per_lane = C / WARP_SIZE;

    // 1. single coalesced read of the row into registers + partial sum
    float v[LN_V2_MAX_PER_LANE];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < LN_V2_MAX_PER_LANE; i++) {
        v[i] = (i < per_lane) ? x[lane + i * WARP_SIZE] : 0.0f;
        sum += v[i];
    }
    const float mean = warp_reduce_sum(sum) / static_cast<float>(C);

    // 2. variance from the registers (two-pass, same numerics as the reference)
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < LN_V2_MAX_PER_LANE; i++) {
        if (i < per_lane) {
            const float d = v[i] - mean;
            sq += d * d;
        }
    }
    const float var = warp_reduce_sum(sq) / static_cast<float>(C);
    const float rstd = 1.0f / sqrtf(var + eps);

    // 3. normalize, scale and shift; coalesced stores
    #pragma unroll
    for (int i = 0; i < LN_V2_MAX_PER_LANE; i++) {
        if (i < per_lane) {
            const int c = lane + i * WARP_SIZE;
            y[c] = (v[i] - mean) * rstd * weight[c] + bias[c];
        }
    }
}

// Launcher: enqueues the selected kernel version on `stream` (Phase 2).
void layernorm_forward(const int version, float* d_out, const float* d_inp,
                        const float* d_weight, const float* d_bias,
                        const int rows, const int C, const float eps, cudaStream_t stream) {
    switch (version) {
        case 1: {
            int block = 128;
            int grid = (rows + block - 1) / block;
            layernorm_forward_kernel<<<grid, block, 0, stream>>>(d_out, d_inp, d_weight, d_bias, rows, C, eps);
            break;
        }

        case 2: {
            if (C % WARP_SIZE != 0 || C > WARP_SIZE * LN_V2_MAX_PER_LANE) {
                std::cerr << "layernorm_forward v2: C must be a multiple of 32 and <= "
                          << WARP_SIZE * LN_V2_MAX_PER_LANE << std::endl;
                std::exit(1);
            }
            const int block = LN_V2_BLOCK;
            const int rows_per_block = block / WARP_SIZE;
            const int grid = (rows + rows_per_block - 1) / rows_per_block;
            layernorm_forward_kernel_v2<<<grid, block, 0, stream>>>(d_out, d_inp, d_weight, d_bias, rows, C, eps);
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Original launcher signature (default stream), kept for the tests and the baseline pipeline.
void layernorm_forward(const int version, float* d_out, const float* d_inp,
                        const float* d_weight, const float* d_bias,
                        const int rows, const int C, const float eps) {
    layernorm_forward(version, d_out, d_inp, d_weight, d_bias, rows, C, eps, nullptr);
}
