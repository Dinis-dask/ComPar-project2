// LayerNorm forward: per-row (rows = B*T) over C channels, affine
// weight/bias.


#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"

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
