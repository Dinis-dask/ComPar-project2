
#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"


// for (int i = 0; i < N; i++) {
//     constexpr float sqrt_2_over_pi = 0.7978845608028654f;
//        float x = inp[i];
//        float cube = 0.044715f * x * x * x;
//        out[i] = 0.5f * x * (1.0f + std::tanh(sqrt_2_over_pi * (x + cube)));
//    }
// Como cada iteração é independente, podemos paralelizar a execução do kernel. Todas as threads podem executar ao mesmo tempo
__global__ static void gelu_forward_kernel(float* out, const float* inp, int N) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < N) {
        constexpr float sqrt_2_over_pi = 0.7978845608028654f;
        float x = inp[i];
        float cube = 0.044715f * x * x * x;
        out[i] = 0.5f * x * (1.0f + tanhf(sqrt_2_over_pi * (x + cube)));
    }
}

// Launcher: enqueues the selected kernel version on `stream` (Phase 2).
void gelu_forward(const int version, float* d_out, const float* d_inp, const int N,
                  cudaStream_t stream) {
    constexpr int block = 256; // TODO: test with other values
    const int grid = (N + block - 1) / block;

    switch (version) {
        case 1:
            gelu_forward_kernel<<<grid, block, 0, stream>>>(d_out, d_inp, N);
            break;

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Original launcher signature (default stream), kept for the tests and the baseline pipeline.
void gelu_forward(const int version, float* d_out, const float* d_inp, const int N) {
    gelu_forward(version, d_out, d_inp, N, nullptr);
}
