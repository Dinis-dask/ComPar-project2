// Softmax forward: numerically-stable row-wise softmax. Sized in the
// standalone test below to match one attention head's score-matrix row
// shape (rows = B*NH*T, C = T) so the benchmark number is representative
// of what this op costs inside the actual attention computation.

#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"
#include "warp_reduce.cuh"


__global__ static void softmax_forward_kernel(float* out, const float* inp, int rows, int C) {
    
    int r = blockIdx.x * blockDim.x + threadIdx.x;

    if (r < rows) {
        const float* x = inp + static_cast<std::size_t>(r) * C;
        float* y = out + static_cast<std::size_t>(r) * C;
        float maxv = x[0];
        for (int c = 1; c < C; c++) if (x[c] > maxv) maxv = x[c];
        float sum = 0.0f;
        for (int c = 0; c < C; c++) {
            float e = expf(x[c] - maxv);
            y[c] = e;
            sum += e;
        }
        for (int c = 0; c < C; c++) y[c] /= sum;
    }
}

// ---------------------------------------------------------------------------
// Softmax v2: one WARP per row, row kept in registers.
//
// Profiling of v1 (RTX 5070, rows = B*NH*T = 4096, C = T = 128) showed:
//  - 32 blocks for 48 SMs (Waves Per SM 0.06, achieved occupancy 8.2%);
//  - uncoalesced accesses (L1/TEX throughput 83% vs 3.9% compute);
//  - each row read three times (max, exp + sum, normalize).
// v2:
//  - one warp per row, 8 rows per 256-thread block -> 512 blocks;
//  - lane l handles columns l, l+32, ...: coalesced loads and stores;
//  - each lane keeps its C/32 values (4 for C = 128) in registers: the row is
//    read once and written once;
//  - row max and sum of exponentials are warp-shuffle reductions (no shared
//    memory, no __syncthreads()). Still numerically stable (subtracts the max).
// Requires C % 32 == 0 and C <= 32 * SM_V2_MAX_PER_LANE.
// ---------------------------------------------------------------------------
#define SM_V2_BLOCK 256          // 8 warps -> 8 rows per block
#define SM_V2_MAX_PER_LANE 8     // registers per lane for the row: supports C <= 256 (= MAX_T)

__global__ static void softmax_forward_kernel_v2(float* out, const float* inp, int rows, int C) {
    const int warps_per_block = blockDim.x / WARP_SIZE;
    const int row = blockIdx.x * warps_per_block + threadIdx.x / WARP_SIZE;  // one warp per row
    const int lane = threadIdx.x % WARP_SIZE;
    if (row >= rows) return;      // the whole warp leaves together (shuffles stay safe)

    const float* x = inp + static_cast<std::size_t>(row) * C;
    float* y = out + static_cast<std::size_t>(row) * C;
    const int per_lane = C / WARP_SIZE;

    // 1. single coalesced read of the row into registers + row maximum
    float v[SM_V2_MAX_PER_LANE];
    float maxv = -3.402823466e+38f;  // -FLT_MAX
    #pragma unroll
    for (int i = 0; i < SM_V2_MAX_PER_LANE; i++) {
        v[i] = (i < per_lane) ? x[lane + i * WARP_SIZE] : -3.402823466e+38f;
        maxv = fmaxf(maxv, v[i]);
    }
    maxv = warp_reduce_max(maxv);

    // 2. exponentials (kept in registers) and their sum
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < SM_V2_MAX_PER_LANE; i++) {
        if (i < per_lane) {
            v[i] = expf(v[i] - maxv);
            sum += v[i];
        }
    }
    sum = warp_reduce_sum(sum);

    // 3. normalize; single coalesced write of the row
    #pragma unroll
    for (int i = 0; i < SM_V2_MAX_PER_LANE; i++)
        if (i < per_lane) y[lane + i * WARP_SIZE] = v[i] / sum;
}

// ---------------------------------------------------------------------------
// Softmax v3: v2 + ONLINE normalizer (assignment Section 3.3; Milakov &
// Gimelshein, "Online normalizer calculation for softmax", arXiv:1805.02867).
//
// v2 needs two dependent warp reductions: first the row max, and only then the
// exponentials and the sum of exponentials. The online normalizer computes the
// max m and the normalizer d = sum(exp(x - m)) TOGETHER: partial results
// (m1, d1) and (m2, d2) of two parts of the row are merged with
//     m = max(m1, m2),  d = d1 * exp(m1 - m) + d2 * exp(m2 - m)
// (the paper's parallel formulation, Section 3.1). So:
//  1. each lane computes (m, d) for its own C/32 values (in registers);
//  2. ONE warp reduction merges the 32 (m, d) pairs with the rule above;
//  3. each lane rescales its exponentials once: y = e * exp(m_lane - m) / d.
// Same memory traffic as v2 (row read once, written once); what changes is the
// reduction: one dependency chain instead of two.
// Requires C % 32 == 0 and C <= 32 * SM_V2_MAX_PER_LANE.
// ---------------------------------------------------------------------------
__global__ static void softmax_forward_kernel_v3(float* out, const float* inp, int rows, int C) {
    const int warps_per_block = blockDim.x / WARP_SIZE;
    const int row = blockIdx.x * warps_per_block + threadIdx.x / WARP_SIZE;  // one warp per row
    const int lane = threadIdx.x % WARP_SIZE;
    if (row >= rows) return;      // the whole warp leaves together (shuffles stay safe)

    const float* x = inp + static_cast<std::size_t>(row) * C;
    float* y = out + static_cast<std::size_t>(row) * C;
    const int per_lane = C / WARP_SIZE;

    // 1. single coalesced read of the row into registers
    float v[SM_V2_MAX_PER_LANE];
    #pragma unroll
    for (int i = 0; i < SM_V2_MAX_PER_LANE; i++)
        v[i] = (i < per_lane) ? x[lane + i * WARP_SIZE] : -3.402823466e+38f;  // -FLT_MAX

    // 2. lane-local (m, d): max of this lane's values and sum of exp(v - m)
    float m_lane = -3.402823466e+38f;
    #pragma unroll
    for (int i = 0; i < SM_V2_MAX_PER_LANE; i++)
        if (i < per_lane) m_lane = fmaxf(m_lane, v[i]);
    float d = 0.0f;
    #pragma unroll
    for (int i = 0; i < SM_V2_MAX_PER_LANE; i++) {
        if (i < per_lane) {
            v[i] = expf(v[i] - m_lane);   // exponentials relative to the LANE max
            d += v[i];
        }
    }

    // 3. one warp reduction of the (m, d) pairs (online normalizer merge rule).
    //    Only the pair with the smaller max needs rescaling, so one expf per step.
    float m = m_lane;
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const float m_other = __shfl_xor_sync(FULL_WARP_MASK, m, offset);
        const float d_other = __shfl_xor_sync(FULL_WARP_MASK, d, offset);
        const float m_new = fmaxf(m, m_other);
        const float scale = expf(fminf(m, m_other) - m_new);  // exp(smaller max - larger max)
        d = (m >= m_other) ? d + d_other * scale : d * scale + d_other;
        m = m_new;
    }
    // every lane now holds the row max m and the normalizer d

    // 4. rescale this lane's exponentials from the lane max to the row max,
    //    normalize, and write the row once (coalesced)
    const float factor = expf(m_lane - m) / d;
    #pragma unroll
    for (int i = 0; i < SM_V2_MAX_PER_LANE; i++)
        if (i < per_lane) y[lane + i * WARP_SIZE] = v[i] * factor;
}

// Launcher: enqueues the selected kernel version on `stream` (Phase 2).
void softmax_forward(const int version, float* d_out, const float* d_inp, const int rows, const int C,
                     cudaStream_t stream) {
    switch (version) {
        case 1: {
            int block = 128;
            int grid = (rows + block - 1) / block;
            softmax_forward_kernel<<<grid, block, 0, stream>>>(d_out, d_inp, rows, C);
            break;
        }

        case 2: {
            if (C % WARP_SIZE != 0 || C > WARP_SIZE * SM_V2_MAX_PER_LANE) {
                std::cerr << "softmax_forward v2: C must be a multiple of 32 and <= "
                          << WARP_SIZE * SM_V2_MAX_PER_LANE << std::endl;
                std::exit(1);
            }
            const int block = SM_V2_BLOCK;
            const int rows_per_block = block / WARP_SIZE;
            const int grid = (rows + rows_per_block - 1) / rows_per_block;
            softmax_forward_kernel_v2<<<grid, block, 0, stream>>>(d_out, d_inp, rows, C);
            break;
        }

        case 3: {
            if (C % WARP_SIZE != 0 || C > WARP_SIZE * SM_V2_MAX_PER_LANE) {
                std::cerr << "softmax_forward v3: C must be a multiple of 32 and <= "
                          << WARP_SIZE * SM_V2_MAX_PER_LANE << std::endl;
                std::exit(1);
            }
            const int block = SM_V2_BLOCK;          // same launch configuration as v2
            const int rows_per_block = block / WARP_SIZE;
            const int grid = (rows + rows_per_block - 1) / rows_per_block;
            softmax_forward_kernel_v3<<<grid, block, 0, stream>>>(d_out, d_inp, rows, C);
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Original launcher signature (default stream), kept for the tests and the baseline pipeline.
void softmax_forward(const int version, float* d_out, const float* d_inp, const int rows, const int C) {
    softmax_forward(version, d_out, d_inp, rows, C, nullptr);
}
