// Attention forward: causal multi-head scaled-dot-product self-attention
// core (GPT-2 style), operating on already-projected Q/K/V (the QKV
// projection itself is a cuBLAS linear layer -- see
// common/cublas_linear.cu -- not part of this kernel).
//
// q, k, v, out: [B, T, NH, HS] contiguous (== [B, T, C] with C = NH*HS).
//
// This is the centerpiece kernel of the project

#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"

#define MAX_T 256  // must be >= the T used at launch; bump if you need a longer sequence

__global__ static void attention_forward_kernel(float* out, const float* q, const float* k,
                                           const float* v, int B, int T, int NH, int HS) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < B * NH * T) {
        int t = idx % T;
        int h = (idx / T) % NH;
        int b = idx / (T * NH);

        int C = NH * HS;
        float scale = 1.0f / sqrtf((float)HS);
        float scores[MAX_T];  

        const float* qt = q + (static_cast<std::size_t>(b) * T + t) * C + static_cast<std::size_t>(h) * HS;

        float maxv = -1e30f;
        for (int t2 = 0; t2 <= t; t2++) {
            const float* kt2 = k + (static_cast<std::size_t>(b) * T + t2) * C + static_cast<std::size_t>(h) * HS;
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
            const float* vt2 = v + (static_cast<std::size_t>(b) * T + t2) * C + static_cast<std::size_t>(h) * HS;
            float w = scores[t2];
            for (int s = 0; s < HS; s++) ot[s] += w * vt2[s];
        }
    }
}


// Launcher: enqueues the selected kernel version on `stream` (Phase 2).
void attention_forward(const int version, float* d_out, const float* d_q, const float* d_k,
                        const float* d_v, const int B, const int T, const int NH, const int HS,
                        cudaStream_t stream) {
    if (T > MAX_T) {
        std::cerr << "attention_forward: T=" << T << " exceeds MAX_T=" << MAX_T
                  << ", bump MAX_T in attention_forward.cu" << std::endl;
        std::exit(1);
    }
    const int total = B * NH * T;
    const int block = 128;  // TODO: test with other values
    int grid = (total + block - 1) / block;

    switch (version) {
        case 1:
            attention_forward_kernel<<<grid, block, 0, stream>>>(d_out, d_q, d_k, d_v, B, T, NH, HS);
            break;

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Original launcher signature (default stream), kept for the tests and the baseline pipeline.
void attention_forward(const int version, float* d_out, const float* d_q, const float* d_k,
                        const float* d_v, const int B, const int T, const int NH, const int HS) {
    attention_forward(version, d_out, d_q, d_k, d_v, B, T, NH, HS, nullptr);
}
