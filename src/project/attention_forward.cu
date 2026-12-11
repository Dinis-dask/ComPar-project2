// Attention forward: causal multi-head scaled-dot-product self-attention
// core (GPT-2 style), operating on already-projected Q/K/V (the QKV
// projection itself is a cuBLAS linear layer -- see
// common/cublas_linear.cu -- not part of this kernel).
//
// q, k, v, out: [B, T, NH, HS] contiguous (== [B, T, C] with C = NH*HS).
// Phase 2: the kernels take the row stride `ld` (in floats) of q/k/v as a
// parameter. ld = C for separate Q/K/V buffers; ld = 3*C when Q, K and V are
// read directly from the interleaved [B*T, 3*C] output of the QKV projection
// (see attention_forward_qkv), which removes the three Q/K/V split copies.
// The output always has row stride C.
//
// This is the centerpiece kernel of the project

#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"
#include "warp_reduce.cuh"

#define MAX_T 256  // must be >= the T used at launch for v1/v2; bump if you need a longer sequence

// Shared-memory tiling parameters for v2 (1 thread per query, shared-memory KV tiling only).
#define ATTN_V2_BQ  64  // queries (and threads) per block (>= 2 warps)
#define ATTN_V2_BKV 32  // keys/values per shared-memory tile

// Shared-memory tiling parameters for v3 (1 warp per query + online softmax).
// ATTN_V3_BQ warps per block; ATTN_V3_BKV = 32 keys/values per shared tile
// (matches WARP_SIZE so each lane holds one key's score/weight for warp-parallel expf).
#define ATTN_V3_BQ  8
#define ATTN_V3_BKV 32

__global__ static void attention_forward_kernel(float* out, const float* q, const float* k,
                                           const float* v, int B, int T, int NH, int HS, int ld) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < B * NH * T) {
        int t = idx % T;
        int h = (idx / T) % NH;
        int b = idx / (T * NH);

        int C = NH * HS;
        float scale = 1.0f / sqrtf((float)HS);
        float scores[MAX_T];  

        const float* qt = q + (static_cast<std::size_t>(b) * T + t) * ld + static_cast<std::size_t>(h) * HS;

        float maxv = -1e30f;
        for (int t2 = 0; t2 <= t; t2++) {
            const float* kt2 = k + (static_cast<std::size_t>(b) * T + t2) * ld + static_cast<std::size_t>(h) * HS;
            float dot = 0.0f;
            for (int s = 0; s < HS; s++) dot += qt[s] * kt2[s];
            dot *= scale;
            scores[t2] = dot;
            if (dot > maxv) maxv = dot;
        }

        float sum = 0.0f;
        for (int t2 = 0; t2 <= t; t2++) {
            float e = expf(scores[t2] - maxv);
            scores[t2] = e;
            sum += e;
        }
        for (int t2 = 0; t2 <= t; t2++) scores[t2] /= sum;

        float* ot = out + (static_cast<std::size_t>(b) * T + t) * C + static_cast<std::size_t>(h) * HS;
        for (int s = 0; s < HS; s++) ot[s] = 0.0f;
        for (int t2 = 0; t2 <= t; t2++) {
            const float* vt2 = v + (static_cast<std::size_t>(b) * T + t2) * ld + static_cast<std::size_t>(h) * HS;
            float w = scores[t2];
            for (int s = 0; s < HS; s++) ot[s] += w * vt2[s];
        }
    }
}


// ---------------------------------------------------------------------------
// Attention v2: shared-memory KV tiling only (1 thread per query).
//
// Keeps v1's 1-thread-per-query mapping and 3-pass softmax, isolating the
// effect of shared-memory tiling for Keys and Values:
//  - 3D grid (ceil(T / ATTN_V2_BQ), NH, B), blockDim.x = ATTN_V2_BQ (64):
//    each block processes ATTN_V2_BQ queries of a single (b, h) head.
//  - Pass 1 (Q * K^T): the block loops over KV tiles of ATTN_V2_BKV (32)
//    tokens up to the block's causal bound (q_tile_end), cooperatively loads
//    each K tile into shared memory (coalesced global reads), synchronizes,
//    and reuses it across all ATTN_V2_BQ queries (all threads in a warp read
//    the same s_tile[j * HS + s] -> shared-memory broadcast, 0 bank conflicts).
//  - Pass 2 (softmax): identical per-thread max / exp / normalize on scores[].
//  - Pass 3 (P * V): reuses the same shared-memory buffer to tile V in chunks
//    of ATTN_V2_BKV tokens across all ATTN_V2_BQ queries.
// ---------------------------------------------------------------------------
__global__ static void attention_forward_kernel_v2(float* __restrict__ out,
                                                   const float* __restrict__ q,
                                                   const float* __restrict__ k,
                                                   const float* __restrict__ v,
                                                   int B, int T, int NH, int HS, int ld) {
    extern __shared__ float s_tile[];  // ATTN_V2_BKV * HS floats (reused for K then V)

    const int b = blockIdx.z;
    const int h = blockIdx.y;
    const int q_tile_start = blockIdx.x * ATTN_V2_BQ;
    const int t = q_tile_start + threadIdx.x;

    const int C = NH * HS;
    const float scale = 1.0f / sqrtf(static_cast<float>(HS));

    const std::size_t bh_offset =      // output: row stride C
        static_cast<std::size_t>(b) * T * C + static_cast<std::size_t>(h) * HS;
    const std::size_t bh_offset_in =   // q/k/v: row stride ld
        static_cast<std::size_t>(b) * T * ld + static_cast<std::size_t>(h) * HS;
    const float* q_head = q + bh_offset_in;
    const float* k_head = k + bh_offset_in;
    const float* v_head = v + bh_offset_in;
    float* out_head = out + bh_offset;

    const float* qt = (t < T) ? (q_head + static_cast<std::size_t>(t) * ld) : nullptr;
    float scores[MAX_T];
    float maxv = -1e30f;

    // Causal bound for the block: no query in this block attends beyond q_tile_end.
    const int q_tile_end = min(q_tile_start + ATTN_V2_BQ - 1, T - 1);

    // Pass 1: tiled Q * K^T using shared memory for K.
    for (int kv_start = 0; kv_start <= q_tile_end; kv_start += ATTN_V2_BKV) {
        const int tile_len = min(ATTN_V2_BKV, T - kv_start);

        // Cooperative coalesced load of K tile into shared memory.
        for (int r = 0; r < tile_len; r++) {
            const float* k_src = k_head + static_cast<std::size_t>(kv_start + r) * ld;
            float* k_dst = s_tile + r * HS;
            for (int c = threadIdx.x; c < HS; c += ATTN_V2_BQ) {
                k_dst[c] = k_src[c];
            }
        }
        __syncthreads();

        if (t < T && kv_start <= t) {
            const int tile_limit = min(tile_len, t - kv_start + 1);
            for (int j = 0; j < tile_limit; j++) {
                const float* kt2 = s_tile + j * HS;
                float dot = 0.0f;
                for (int s = 0; s < HS; s++) dot += qt[s] * kt2[s];
                dot *= scale;
                scores[kv_start + j] = dot;
                if (dot > maxv) maxv = dot;
            }
        }
        __syncthreads();
    }

    // Pass 2: standard per-query softmax over scores[0..t].
    if (t < T) {
        float sum = 0.0f;
        for (int t2 = 0; t2 <= t; t2++) {
            float e = expf(scores[t2] - maxv);
            scores[t2] = e;
            sum += e;
        }
        for (int t2 = 0; t2 <= t; t2++) scores[t2] /= sum;
    }

    // Pass 3: tiled P * V using shared memory for V.
    float* ot = (t < T) ? (out_head + static_cast<std::size_t>(t) * C) : nullptr;
    if (t < T) {
        for (int s = 0; s < HS; s++) ot[s] = 0.0f;
    }

    for (int kv_start = 0; kv_start <= q_tile_end; kv_start += ATTN_V2_BKV) {
        const int tile_len = min(ATTN_V2_BKV, T - kv_start);

        // Cooperative coalesced load of V tile into shared memory.
        for (int r = 0; r < tile_len; r++) {
            const float* v_src = v_head + static_cast<std::size_t>(kv_start + r) * ld;
            float* v_dst = s_tile + r * HS;
            for (int c = threadIdx.x; c < HS; c += ATTN_V2_BQ) {
                v_dst[c] = v_src[c];
            }
        }
        __syncthreads();

        if (t < T && kv_start <= t) {
            const int tile_limit = min(tile_len, t - kv_start + 1);
            for (int j = 0; j < tile_limit; j++) {
                const float* vt2 = s_tile + j * HS;
                const float w = scores[kv_start + j];
                for (int s = 0; s < HS; s++) ot[s] += w * vt2[s];
            }
        }
        __syncthreads();
    }
}


// ---------------------------------------------------------------------------
// Attention v3: shared-memory KV tiling + warp-per-query + online softmax.
//
// Builds on v2's shared-memory KV tiling by addressing its remaining limits:
//  - 1 warp (32 lanes) per query instead of 1 thread per query:
//    * coalesced loads of Q[t] into registers and single coalesced write of O[t]
//      (no repeated global read-modify-writes of ot[s]);
//    * 8 warps per block (256 threads) -> 512 blocks for B=8, T=128, NH=4;
//    * dot products use warp-shuffle reductions (warp_reduce_sum) with
//      bank-conflict-free shared-memory reads.
//  - Per-tile online softmax (FlashAttention-style):
//    * eliminates the scores[MAX_T] local-memory array (no register/local
//      spilling and no MAX_T sequence length limit);
//    * all 32 lanes compute expf in parallel once per 32-key tile and rescale
//      the output accumulator once per tile.
// ---------------------------------------------------------------------------
template <int HS_PER_LANE>
__global__ static void attention_forward_kernel_v3(float* __restrict__ out,
                                                   const float* __restrict__ q,
                                                   const float* __restrict__ k,
                                                   const float* __restrict__ v,
                                                   int B, int T, int NH, int HS, int ld) {
    extern __shared__ float smem[];
    float* s_K = smem;
    float* s_V = smem + ATTN_V3_BKV * HS;

    const int b = blockIdx.z;
    const int h = blockIdx.y;
    const int q_tile_start = blockIdx.x * ATTN_V3_BQ;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int t = q_tile_start + warp_id;

    const int C = NH * HS;
    const float scale = rsqrtf(static_cast<float>(HS));

    const std::size_t bh_offset =      // output: row stride C
        static_cast<std::size_t>(b) * T * C + static_cast<std::size_t>(h) * HS;
    const std::size_t bh_offset_in =   // q/k/v: row stride ld
        static_cast<std::size_t>(b) * T * ld + static_cast<std::size_t>(h) * HS;
    const float* q_head = q + bh_offset_in;
    const float* k_head = k + bh_offset_in;
    const float* v_head = v + bh_offset_in;
    float* out_head = out + bh_offset;

    // Load this warp's query vector Q[t] once (coalesced) into registers.
    float q_reg[HS_PER_LANE];
    float o_reg[HS_PER_LANE];
    #pragma unroll
    for (int i = 0; i < HS_PER_LANE; i++) {
        const int c = lane + i * WARP_SIZE;
        q_reg[i] = (t < T && c < HS) ? q_head[static_cast<std::size_t>(t) * ld + c] : 0.0f;
        o_reg[i] = 0.0f;
    }

    float m = -3.402823466e+38f;  // running max score for query t
    float l = 0.0f;               // running sum of exp(score - m)

    // Causal bound for the entire block: no query in this block attends beyond q_tile_end.
    const int q_tile_end = min(q_tile_start + ATTN_V3_BQ - 1, T - 1);

    for (int kv_start = 0; kv_start <= q_tile_end; kv_start += ATTN_V3_BKV) {
        const int tile_len = min(ATTN_V3_BKV, T - kv_start);

        // Cooperatively load K and V tile [kv_start .. kv_start + tile_len - 1]
        // into shared memory (coalesced global reads, bank-conflict-free smem writes).
        for (int r = warp_id; r < tile_len; r += ATTN_V3_BQ) {
            const std::size_t row_off = static_cast<std::size_t>(kv_start + r) * ld;
            const float* k_src = k_head + row_off;
            const float* v_src = v_head + row_off;
            float* k_dst = s_K + r * HS;
            float* v_dst = s_V + r * HS;
            #pragma unroll
            for (int i = 0; i < HS_PER_LANE; i++) {
                const int c = lane + i * WARP_SIZE;
                if (c < HS) {
                    k_dst[c] = k_src[c];
                    v_dst[c] = v_src[c];
                }
            }
        }
        __syncthreads();

        // Each warp processes its query t against all valid causal keys in the shared tile.
        if (t < T && kv_start <= t) {
            const int tile_limit = min(tile_len, t - kv_start + 1);

            // 1. Compute scaled dot-product scores Q[t] . K[kv_start + j] and tile max.
            //    Lane j holds score[j] in register my_score.
            float my_score = -3.402823466e+38f;
            float m_tile = -3.402823466e+38f;
            for (int j = 0; j < tile_limit; j++) {
                const float* k_row = s_K + j * HS;
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < HS_PER_LANE; i++) {
                    const int c = lane + i * WARP_SIZE;
                    if (c < HS) dot = fmaf(q_reg[i], k_row[c], dot);
                }
                dot = warp_reduce_sum(dot) * scale;
                m_tile = fmaxf(m_tile, dot);
                if (lane == j) my_score = dot;
            }

            // 2. Online softmax update once per tile; all 32 lanes compute expf in parallel.
            const float m_new = fmaxf(m, m_tile);
            const float alpha = (kv_start == 0) ? 0.0f : expf(m - m_new);
            const float my_p = (lane < tile_limit) ? expf(my_score - m_new) : 0.0f;
            const float l_tile = warp_reduce_sum(my_p);

            l = l * alpha + l_tile;
            m = m_new;

            if (kv_start > 0) {
                #pragma unroll
                for (int i = 0; i < HS_PER_LANE; i++) o_reg[i] *= alpha;
            }

            // 3. Accumulate weighted V from shared memory.
            for (int j = 0; j < tile_limit; j++) {
                const float p = __shfl_sync(FULL_WARP_MASK, my_p, j);
                const float* v_row = s_V + j * HS;
                #pragma unroll
                for (int i = 0; i < HS_PER_LANE; i++) {
                    const int c = lane + i * WARP_SIZE;
                    if (c < HS) o_reg[i] = fmaf(p, v_row[c], o_reg[i]);
                }
            }
        }

        __syncthreads();
    }

    // Final normalization and single coalesced write to global memory.
    if (t < T) {
        const float inv_l = 1.0f / l;
        float* o_dst = out_head + static_cast<std::size_t>(t) * C;
        #pragma unroll
        for (int i = 0; i < HS_PER_LANE; i++) {
            const int c = lane + i * WARP_SIZE;
            if (c < HS) o_dst[c] = o_reg[i] * inv_l;
        }
    }
}


// Common launcher: selected kernel version, q/k/v with row stride `ld`, on `stream`.
static void attention_launch(const int version, float* d_out, const float* d_q, const float* d_k,
                             const float* d_v, const int ld, const int B, const int T, const int NH,
                             const int HS, cudaStream_t stream) {
    switch (version) {
        case 1: {
            if (T > MAX_T) {
                std::cerr << "attention_forward v1: T=" << T << " exceeds MAX_T=" << MAX_T
                          << ", bump MAX_T in attention_forward.cu" << std::endl;
                std::exit(1);
            }
            const int total = B * NH * T;
            const int block = 128;
            const int grid = (total + block - 1) / block;
            attention_forward_kernel<<<grid, block, 0, stream>>>(d_out, d_q, d_k, d_v, B, T, NH, HS, ld);
            break;
        }

        case 2: {
            if (T > MAX_T) {
                std::cerr << "attention_forward v2: T=" << T << " exceeds MAX_T=" << MAX_T
                          << ", bump MAX_T in attention_forward.cu" << std::endl;
                std::exit(1);
            }
            const dim3 block(ATTN_V2_BQ);
            const dim3 grid((T + ATTN_V2_BQ - 1) / ATTN_V2_BQ, NH, B);
            const std::size_t smem_bytes = ATTN_V2_BKV * static_cast<std::size_t>(HS) * sizeof(float);
            attention_forward_kernel_v2<<<grid, block, smem_bytes, stream>>>(
                d_out, d_q, d_k, d_v, B, T, NH, HS, ld);
            break;
        }

        case 3: {
            const dim3 block(ATTN_V3_BQ * WARP_SIZE);
            const dim3 grid((T + ATTN_V3_BQ - 1) / ATTN_V3_BQ, NH, B);
            const std::size_t smem_bytes = 2 * ATTN_V3_BKV * static_cast<std::size_t>(HS) * sizeof(float);

            if (HS <= 32) {
                attention_forward_kernel_v3<1><<<grid, block, smem_bytes, stream>>>(
                    d_out, d_q, d_k, d_v, B, T, NH, HS, ld);
            } else if (HS <= 64) {
                attention_forward_kernel_v3<2><<<grid, block, smem_bytes, stream>>>(
                    d_out, d_q, d_k, d_v, B, T, NH, HS, ld);
            } else if (HS <= 128) {
                attention_forward_kernel_v3<4><<<grid, block, smem_bytes, stream>>>(
                    d_out, d_q, d_k, d_v, B, T, NH, HS, ld);
            } else if (HS <= 256) {
                attention_forward_kernel_v3<8><<<grid, block, smem_bytes, stream>>>(
                    d_out, d_q, d_k, d_v, B, T, NH, HS, ld);
            } else {
                std::cerr << "attention_forward v3: HS=" << HS << " exceeds max supported 256" << std::endl;
                std::exit(1);
            }
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Launcher: separate Q/K/V buffers (row stride C), enqueued on `stream` (Phase 2).
void attention_forward(const int version, float* d_out, const float* d_q, const float* d_k,
                        const float* d_v, const int B, const int T, const int NH, const int HS,
                        cudaStream_t stream) {
    attention_launch(version, d_out, d_q, d_k, d_v, NH * HS, B, T, NH, HS, stream);
}

// Original launcher signature (default stream), kept for the tests and the baseline pipeline.
void attention_forward(const int version, float* d_out, const float* d_q, const float* d_k,
                        const float* d_v, const int B, const int T, const int NH, const int HS) {
    attention_forward(version, d_out, d_q, d_k, d_v, B, T, NH, HS, nullptr);
}

// Phase 2: attention reading Q, K and V directly from the interleaved output of
// the QKV projection, d_qkv = [B*T, 3*C] (Q, K, V concatenated per row), so the
// pipeline no longer needs the three cudaMemcpy2D split copies. Q starts at
// column 0, K at column C and V at column 2*C of each row; the row stride is 3*C.
void attention_forward_qkv(const int version, float* d_out, const float* d_qkv,
                           const int B, const int T, const int NH, const int HS, cudaStream_t stream) {
    const int C = NH * HS;
    attention_launch(version, d_out, d_qkv, d_qkv + C, d_qkv + 2 * C, 3 * C, B, T, NH, HS, stream);
}
