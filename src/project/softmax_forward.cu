// Softmax forward: numerically-stable row-wise softmax. Sized in the
// standalone test below to match one attention head's score-matrix row
// shape (rows = B*NH*T, C = T) so the benchmark number is representative
// of what this op costs inside the actual attention computation.

#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"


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
