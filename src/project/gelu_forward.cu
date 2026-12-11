
#include <cuda_runtime.h>
#include <cstdint>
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

__device__ __forceinline__ static float gelu_elem(const float x) {
    constexpr float sqrt_2_over_pi = 0.7978845608028654f;
    const float cube = 0.044715f * x * x * x;
    return 0.5f * x * (1.0f + tanhf(sqrt_2_over_pi * (x + cube)));
}

// ---------------------------------------------------------------------------
// GELU v2: vectorized 128-bit (float4) memory accesses.
//
// Each thread loads 4 consecutive floats (16 bytes, the largest natively
// supported word size — Lecture 10-12, slides 35 & 51) in a single coalesced
// 128-bit load, evaluates GELU on all 4 elements (exposing ILP across the 4
// tanhf calls), and writes 4 floats with a single 128-bit store. This cuts
// memory instructions and launched threads by 4x while keeping warp accesses
// coalesced (32 threads x 16 B = 512 B contiguous per warp).
//
// Requires 16-byte aligned pointers (checked by the launcher; falls back to
// v1 otherwise). Any trailing N % 4 elements are handled by thread idx == vecN.
// ---------------------------------------------------------------------------
__global__ static void gelu_forward_kernel_v2(float* __restrict__ out,
                                              const float* __restrict__ inp,
                                              int N) {
    const int vecN = N / 4;
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < vecN) {
        const float4 v = reinterpret_cast<const float4*>(inp)[idx];
        float4 y;
        y.x = gelu_elem(v.x);
        y.y = gelu_elem(v.y);
        y.z = gelu_elem(v.z);
        y.w = gelu_elem(v.w);
        reinterpret_cast<float4*>(out)[idx] = y;
    } else if (idx == vecN) {
        for (int i = vecN * 4; i < N; i++) {
            out[i] = gelu_elem(inp[i]);
        }
    }
}

// Launcher: enqueues the selected kernel version on `stream` (Phase 2).
void gelu_forward(const int version, float* d_out, const float* d_inp, const int N,
                  cudaStream_t stream) {
    if (N <= 0) return;

    switch (version) {
        case 1: {
            constexpr int block = 256; // TODO: test with other values
            const int grid = (N + block - 1) / block;
            gelu_forward_kernel<<<grid, block, 0, stream>>>(d_out, d_inp, N);
            break;
        }

        case 2: {
            constexpr int block = 256;
            const bool aligned =
                (reinterpret_cast<std::uintptr_t>(d_out) % alignof(float4) == 0) &&
                (reinterpret_cast<std::uintptr_t>(d_inp) % alignof(float4) == 0);
            if (aligned) {
                const int num_threads = (N + 3) / 4;
                const int grid = (num_threads + block - 1) / block;
                gelu_forward_kernel_v2<<<grid, block, 0, stream>>>(d_out, d_inp, N);
            } else {
                const int grid = (N + block - 1) / block;
                gelu_forward_kernel<<<grid, block, 0, stream>>>(d_out, d_inp, N);
            }
            break;
        }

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
