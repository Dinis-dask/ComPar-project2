
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include "project.h"

//for (int i = 0; i < N; i++) {
//     out[i] = inp1[i] + inp2[i];
//}
//Como cada iteração é independente, podemos paralelizar a execução do kernel. Todas as threads podem executar ao mesmo tempo
__global__ static void residual_forward_kernel(float* out, const float* a, const float* b, int N) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < N) {
        out[i] = a[i] + b[i];
    }
}

// ---------------------------------------------------------------------------
// Residual Addition v2: vectorized 128-bit (float4) memory accesses.
//
// Residual addition is strictly memory-bandwidth bound (2 reads + 1 write per
// addition). Each thread loads 4 consecutive floats from `a` and `b` using
// 128-bit float4 loads (the largest natively supported word size — Lecture
// 10-12, slides 35 & 51), performs 4 independent additions, and writes 4 floats
// with a single 128-bit store. This cuts memory instructions and launched
// threads by 4x while keeping warp accesses coalesced (512 B contiguous/warp).
//
// Requires 16-byte aligned pointers (checked by the launcher; falls back to
// v1 otherwise). Any trailing N % 4 elements are handled by thread idx == vecN.
// ---------------------------------------------------------------------------
__global__ static void residual_forward_kernel_v2(float* __restrict__ out,
                                                  const float* __restrict__ a,
                                                  const float* __restrict__ b,
                                                  int N) {
    const int vecN = N / 4;
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < vecN) {
        const float4 va = reinterpret_cast<const float4*>(a)[idx];
        const float4 vb = reinterpret_cast<const float4*>(b)[idx];
        float4 y;
        y.x = va.x + vb.x;
        y.y = va.y + vb.y;
        y.z = va.z + vb.z;
        y.w = va.w + vb.w;
        reinterpret_cast<float4*>(out)[idx] = y;
    } else if (idx == vecN) {
        for (int i = vecN * 4; i < N; i++) {
            out[i] = a[i] + b[i];
        }
    }
}


// Launcher: enqueues the selected kernel version on `stream` (Phase 2).
void residual_forward(const int version, float* d_out, const float* d_a, const float* d_b, const int N,
                      cudaStream_t stream) {
    if (N <= 0) return;

    switch (version) {
        case 1: {
            constexpr int block = 128; // TODO: test with other values
            const int grid = (N + block - 1) / block;
            residual_forward_kernel<<<grid, block, 0, stream>>>(d_out, d_a, d_b, N);
            break;
        }

        case 2: {
            constexpr int block = 256;
            const bool aligned =
                (reinterpret_cast<std::uintptr_t>(d_out) % alignof(float4) == 0) &&
                (reinterpret_cast<std::uintptr_t>(d_a) % alignof(float4) == 0) &&
                (reinterpret_cast<std::uintptr_t>(d_b) % alignof(float4) == 0);
            if (aligned) {
                const int num_threads = (N + 3) / 4;
                const int grid = (num_threads + block - 1) / block;
                residual_forward_kernel_v2<<<grid, block, 0, stream>>>(d_out, d_a, d_b, N);
            } else {
                const int grid = (N + block - 1) / block;
                residual_forward_kernel<<<grid, block, 0, stream>>>(d_out, d_a, d_b, N);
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
void residual_forward(const int version, float* d_out, const float* d_a, const float* d_b, const int N) {
    residual_forward(version, d_out, d_a, d_b, N, nullptr);
}
