// Warp-level reductions shared by the optimized (v2) LayerNorm and Softmax
// kernels (Lecture 10-12, "Warp-Level Primitives"; NVIDIA blog "Using CUDA
// Warp-Level Primitives").
//
// The 32 lanes of a warp exchange registers directly with __shfl_xor_sync, so
// a reduction needs no shared memory and no __syncthreads(). The xor
// ("butterfly") pattern leaves the result in EVERY lane, which the kernels
// need: all lanes use the mean / max / sum afterwards.
//
// All 32 lanes of the warp must call these functions (full mask).

#ifndef COMPAR2627_WARP_REDUCE_CUH
#define COMPAR2627_WARP_REDUCE_CUH

#include <cuda_runtime.h>

#define WARP_SIZE 32
#define FULL_WARP_MASK 0xffffffffu

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        val += __shfl_xor_sync(FULL_WARP_MASK, val, offset);
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        val = fmaxf(val, __shfl_xor_sync(FULL_WARP_MASK, val, offset));
    return val;
}

#endif // COMPAR2627_WARP_REDUCE_CUH
