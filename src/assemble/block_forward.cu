// Pipeline for one pre-LN transformer block, GPT-2/llm.c style
// (causal self-attention, not a bidirectional/BERT-style encoder):
//
//   LN1 -> QKV projection (cuBLAS) -> attention -> output projection (cuBLAS)
//       -> residual add -> LN2 -> FFN (linear -> GELU -> linear, cuBLAS + gelu kernel)
//       -> residual add
//
// This links against the kernel launcher functions declared in
// project.h. Once you've implemented and validated your optimized kernels
// individually, swap them in here by adding a preset (see KernelVersions).
//
// Usage: block_forward [preset] [gpu|cpu|streams|e2e|graph] [nstreams]
//   preset   combination of kernel versions to use (default 1 = all v1); each
//            kernel can use a different version (README, Phase 2: "choosing
//            the best version of each kernel (they need not share a number)").
//            The table of presets is in versions_for_preset().
//   gpu      (default) time the GPU forward pass, then check its output
//            against the CPU reference chain (the check is not timed)
//   cpu      time the CPU reference chain only (the baseline for speedups)
//
// Phase 2 (asynchronous operations and CUDA streams):
//   streams  same timed region as `gpu` (device input -> device output), but
//            the batch is split into `nstreams` slices (default 4), each one
//            running the whole block on its own non-blocking CUDA stream, so
//            kernels of different slices can execute concurrently.
//   e2e      end-to-end time per forward pass INCLUDING the activation
//            transfers (input x host->device, output device->host); weights
//            stay resident on the device. `nstreams` = 0 is the synchronous
//            baseline (pageable memory + cudaMemcpy + default stream);
//            `nstreams` >= 1 uses pinned memory + cudaMemcpyAsync with the
//            batch split into `nstreams` slices, so the transfers of one slice
//            overlap the computation of the others. Default: 4.
//   graph    captures the multi-stream fork/join DAG (`nstreams` streams)
//            into a CUDA Graph once and replays it with cudaGraphLaunch,
//            eliminating per-op CPU/driver launch overhead (Lec 10-12, p. 30).
//   Every GPU mode checks its output against the CPU reference chain.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include "project.h"
#include "reference.h"
#include "rng.h"
#include "linear_forward.h"

// Model sizes (the assignment's reference model).
static constexpr int B = 8, T = 128, C = 256, NH = 4, HS = C / NH, FFN = 4 * C;
static constexpr int ROWS = B * T;
static constexpr float EPS = 1e-5f;

// Number of timed GPU forward passes (after one untimed warm-up pass,
// which absorbs one-off costs such as cuBLAS initialization).
static constexpr int GPU_REPS = 10;

// Input and weights, shared by the GPU and CPU pipelines.
namespace {
struct Params {
    float *x;
    float *ln1_w, *ln1_b, *qkv_w, *attn_proj_w;
    float *ln2_w, *ln2_b, *ffn1_w, *ffn2_w;
};
}

static float *to_device(const float *h, std::size_t n) {
    float *d;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d, h, n * sizeof(float), cudaMemcpyHostToDevice));
    return d;
}

static float *device_alloc(std::size_t n) {
    float *d;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
    return d;
}

static void check_cublas(cublasStatus_t status, const char *what) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::cerr << "cuBLAS error in " << what << ": status " << static_cast<int>(status) << std::endl;
        std::exit(1);
    }
}

static float *host_alloc(std::size_t n) {
    return static_cast<float*>(std::malloc(n * sizeof(float)));
}

// ----------------------------------------------------------------------
// Random, untrained input + weights. This checks the pipeline *computes
// the right thing*, not that it produces meaningful text; the same
// values are used on the GPU path and the CPU reference chain so the two
// are directly comparable.
// ----------------------------------------------------------------------
static Params make_host_params() {
    Params h{
        host_alloc(static_cast<std::size_t>(ROWS) * C),
        host_alloc(C),
        host_alloc(C),
        host_alloc(static_cast<std::size_t>(3) * C * C),
        host_alloc(C * C),
        host_alloc(C),
        host_alloc(C),
        host_alloc(static_cast<std::size_t>(FFN) * C),
        host_alloc(C * FFN)
    };

    fill_random(h.x, ROWS * C, -1.0f, 1.0f);
    fill_random(h.ln1_w, C, 0.8f, 1.2f);
    fill_random(h.ln1_b, C, -0.1f, 0.1f);
    fill_random(h.qkv_w, 3 * C * C, -0.1f, 0.1f);
    fill_random(h.attn_proj_w, C * C, -0.1f, 0.1f);
    fill_random(h.ln2_w, C, 0.8f, 1.2f);
    fill_random(h.ln2_b, C, -0.1f, 0.1f);
    fill_random(h.ffn1_w, FFN * C, -0.1f, 0.1f);
    fill_random(h.ffn2_w, C * FFN, -0.1f, 0.1f);
    return h;
}

static void free_host_params(const Params &h) {
    std::free(h.x);
    std::free(h.ln1_w);
    std::free(h.ln1_b);
    std::free(h.qkv_w);
    std::free(h.attn_proj_w);
    std::free(h.ln2_w);
    std::free(h.ln2_b);
    std::free(h.ffn1_w);
    std::free(h.ffn2_w);
}

// ----------------------------------------------------------------------
// GPU pipeline
// ----------------------------------------------------------------------

// Intermediate device buffers of the GPU forward pass.
namespace {
struct GpuBuffers {
    float *ln1_out, *qkv, *q, *k, *v, *attn_out, *attn_proj_out;
    float *resid1, *ln2_out, *ffn1_out, *gelu_out, *ffn2_out, *resid2;
};
}

static GpuBuffers make_gpu_buffers() {
    GpuBuffers b{
        device_alloc(static_cast<std::size_t>(ROWS) * C),
        device_alloc(static_cast<std::size_t>(ROWS) * 3 * C),
        device_alloc(static_cast<std::size_t>(ROWS) * C),
        device_alloc(static_cast<std::size_t>(ROWS) * C),
        device_alloc(static_cast<std::size_t>(ROWS) * C),
        device_alloc(static_cast<std::size_t>(ROWS) * C),
        device_alloc(static_cast<std::size_t>(ROWS) * C),
        device_alloc(static_cast<std::size_t>(ROWS) * C),
        device_alloc(static_cast<std::size_t>(ROWS) * C),
        device_alloc(static_cast<std::size_t>(ROWS) * FFN),
        device_alloc(static_cast<std::size_t>(ROWS) * FFN),
        device_alloc(static_cast<std::size_t>(ROWS) * C),
        device_alloc(static_cast<std::size_t>(ROWS) * C)
    };
    return b;
}

static void free_gpu_buffers(const GpuBuffers &b) {
    float *all[] = {
        b.ln1_out, b.qkv, b.q, b.k, b.v, b.attn_out, b.attn_proj_out,
        b.resid1, b.ln2_out, b.ffn1_out, b.gelu_out, b.ffn2_out, b.resid2
    };
    for (float *p: all) CUDA_CHECK(cudaFree(p));
}

// ----------------------------------------------------------------------
// Phase 2: choosing the best version of each kernel.
//
// The kernels are optimized independently and do not have the same number of
// versions, so a single version number for the whole pipeline is not enough
// (e.g. "version 2" for every kernel fails as soon as one kernel has no v2,
// and forces every kernel to change at the same time). A preset selects one
// version per kernel. Each preset adds ONE optimization on top of the previous
// one, so the contribution of every optimization to the whole forward pass can
// be measured separately; the last preset is the best version of each kernel.
// The SoftMax kernel is not part of the pipeline (attention computes its own
// softmax internally), so it has no entry here.
// ----------------------------------------------------------------------
namespace {
struct KernelVersions {
    int layernorm;
    int attention;
    int residual;
    int gelu;
    bool qkv_direct;  // attention reads Q/K/V directly from the [rows, 3*C] QKV buffer (no split copies)
};
}

static constexpr int NUM_PRESETS = 7;

static KernelVersions versions_for_preset(int preset) {
    switch (preset) {
        //        LN  attn res gelu  qkv_direct
        case 1: return {1, 1, 1, 1, false};  // baseline: every kernel in v1
        case 2: return {2, 1, 1, 1, false};  // + LayerNorm v2 (one warp per row)
        case 3: return {2, 2, 1, 1, false};  // + Attention v2 (shared-memory KV tiling)
        case 4: return {2, 3, 1, 1, false};  // + Attention v3 (tiling + warp per query + online softmax)
        case 5: return {2, 3, 2, 1, false};  // + Residual v2 (float4)
        case 6: return {2, 3, 2, 2, false};  // + GELU v2 (float4) -> best version of each kernel (to confirm by measuring)
        case 7: return {2, 3, 2, 2, true};   // + no Q/K/V split copies (attention reads the interleaved QKV buffer)
        default:
            std::cerr << "Unknown preset " << preset << " (valid: 1.." << NUM_PRESETS << ")" << std::endl;
            std::exit(1);
    }
}

static void print_preset(int preset) {
    const KernelVersions kv = versions_for_preset(preset);
    printf("Preset %d: layernorm=v%d attention=v%d residual=v%d gelu=v%d qkv_split=%s\n",
           preset, kv.layernorm, kv.attention, kv.residual, kv.gelu,
           kv.qkv_direct ? "no (attention reads the QKV buffer directly)" : "yes (3 cudaMemcpy2D)");
}

// One forward pass on the GPU. Input and weights in `d` (device
// pointers); result left in b.resid2. Does not end with a device
// synchronization: callers must synchronize before reading the result.
static void gpu_forward(int preset, cublasHandle_t cublas, const Params &d, const GpuBuffers &b) {
    const KernelVersions kv = versions_for_preset(preset);
    layernorm_forward(kv.layernorm, b.ln1_out, d.x, d.ln1_w, d.ln1_b, ROWS, C, EPS);
    linear_forward_cublas(cublas, b.qkv, b.ln1_out, d.qkv_w, ROWS, C, 3 * C);

    // b.qkv is [ROWS, 3*C] (Q, K, V concatenated per row); attention_forward
    // expects each of Q/K/V as its own contiguous [ROWS, C] buffer, so pull
    // the three C-wide column slices out with a strided 2D device-to-device
    // copy (src pitch 3*C floats/row, dst pitch C floats/row).
    //
    // Phase 2 (qkv_direct): skip the copies and let attention read Q, K and V
    // straight from b.qkv with row stride 3*C.
    if (kv.qkv_direct) {
        attention_forward_qkv(kv.attention, b.attn_out, b.qkv, B, T, NH, HS, nullptr);
    }
    else {
        CUDA_CHECK(cudaMemcpy2D(b.q, C * sizeof(float), b.qkv + 0 * C, 3 * C * sizeof(float),
                                C * sizeof(float), ROWS, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy2D(b.k, C * sizeof(float), b.qkv + 1 * C, 3 * C * sizeof(float),
                                C * sizeof(float), ROWS, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy2D(b.v, C * sizeof(float), b.qkv + 2 * C, 3 * C * sizeof(float),
                                C * sizeof(float), ROWS, cudaMemcpyDeviceToDevice));
        attention_forward(kv.attention, b.attn_out, b.q, b.k, b.v, B, T, NH, HS);
    }
    linear_forward_cublas(cublas, b.attn_proj_out, b.attn_out, d.attn_proj_w, ROWS, C, C);
    residual_forward(kv.residual, b.resid1, d.x, b.attn_proj_out, ROWS * C);
    layernorm_forward(kv.layernorm, b.ln2_out, b.resid1, d.ln2_w, d.ln2_b, ROWS, C, EPS);
    linear_forward_cublas(cublas, b.ffn1_out, b.ln2_out, d.ffn1_w, ROWS, C, FFN);
    gelu_forward(kv.gelu, b.gelu_out, b.ffn1_out, ROWS * FFN);
    linear_forward_cublas(cublas, b.ffn2_out, b.gelu_out, d.ffn2_w, ROWS, FFN, C);
    residual_forward(kv.residual, b.resid2, b.resid1, b.ffn2_out, ROWS * C);
}

// ----------------------------------------------------------------------
// Phase 2: batch-sliced forward pass on CUDA streams
// ----------------------------------------------------------------------

// One forward pass over the sequences [b0, b0 + nb) of the batch, enqueued on
// `stream`. `cublas` must already be bound to that same stream
// (cublasSetStream), otherwise the GEMMs would run on the default stream.
//
// Every op of the block is either row-wise (layernorm, linear layers, GELU,
// residual) or works within one sequence (attention), so a contiguous range of
// sequences is a fully independent slice of the computation: it reads and
// writes only rows [b0*T, (b0+nb)*T) of every buffer. Slices on different
// streams therefore need no synchronization between them.
static void gpu_forward_range(int preset, cublasHandle_t cublas, cudaStream_t stream,
                              const Params &d, const GpuBuffers &b, int b0, int nb) {
    const KernelVersions kv = versions_for_preset(preset);
    const int rows = nb * T;
    const std::size_t r0 = static_cast<std::size_t>(b0) * T;  // first row of the slice
    const std::size_t oC = r0 * C, o3C = r0 * 3 * C, oF = r0 * FFN;

    layernorm_forward(kv.layernorm, b.ln1_out + oC, d.x + oC, d.ln1_w, d.ln1_b, rows, C, EPS, stream);
    linear_forward_cublas(cublas, b.qkv + o3C, b.ln1_out + oC, d.qkv_w, rows, C, 3 * C);

    if (kv.qkv_direct) {
        // Phase 2: no split copies; attention reads the slice of the QKV buffer directly.
        attention_forward_qkv(kv.attention, b.attn_out + oC, b.qkv + o3C, nb, T, NH, HS, stream);
    }
    else {
        // QKV split, stream-ordered and asynchronous w.r.t. the host.
        CUDA_CHECK(cudaMemcpy2DAsync(b.q + oC, C * sizeof(float), b.qkv + o3C + 0 * C, 3 * C * sizeof(float),
                                     C * sizeof(float), rows, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpy2DAsync(b.k + oC, C * sizeof(float), b.qkv + o3C + 1 * C, 3 * C * sizeof(float),
                                     C * sizeof(float), rows, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpy2DAsync(b.v + oC, C * sizeof(float), b.qkv + o3C + 2 * C, 3 * C * sizeof(float),
                                     C * sizeof(float), rows, cudaMemcpyDeviceToDevice, stream));
        attention_forward(kv.attention, b.attn_out + oC, b.q + oC, b.k + oC, b.v + oC, nb, T, NH, HS, stream);
    }
    linear_forward_cublas(cublas, b.attn_proj_out + oC, b.attn_out + oC, d.attn_proj_w, rows, C, C);
    residual_forward(kv.residual, b.resid1 + oC, d.x + oC, b.attn_proj_out + oC, rows * C, stream);
    layernorm_forward(kv.layernorm, b.ln2_out + oC, b.resid1 + oC, d.ln2_w, d.ln2_b, rows, C, EPS, stream);
    linear_forward_cublas(cublas, b.ffn1_out + oF, b.ln2_out + oC, d.ffn1_w, rows, C, FFN);
    gelu_forward(kv.gelu, b.gelu_out + oF, b.ffn1_out + oF, rows * FFN, stream);
    linear_forward_cublas(cublas, b.ffn2_out + oC, b.gelu_out + oF, d.ffn2_w, rows, FFN, C);
    residual_forward(kv.residual, b.resid2 + oC, b.resid1 + oC, b.ffn2_out + oC, rows * C, stream);
}

// A set of CUDA streams, each owning one slice of the batch.
namespace {
struct StreamSet {
    std::vector<cudaStream_t> streams;
    std::vector<cublasHandle_t> cublas;  // one cuBLAS handle per stream
    std::vector<cudaEvent_t> done;       // join events (end of each stream's work)
    std::vector<int> b0, nb;             // batch slice [b0, b0 + nb) of each stream
};
}

// Creates `n` streams and splits the B sequences among them as evenly as
// possible. The streams are created non-blocking so that they never
// synchronize implicitly with the legacy default stream (Lecture 10, slide 8).
static StreamSet make_stream_set(int n) {
    StreamSet s;
    for (int i = 0; i < n; i++) {
        const int lo = B * i / n, hi = B * (i + 1) / n;
        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        cublasHandle_t handle;
        check_cublas(cublasCreate(&handle), "cublasCreate");
        check_cublas(cublasSetStream(handle, stream), "cublasSetStream");
        cudaEvent_t ev;
        CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        s.streams.push_back(stream);
        s.cublas.push_back(handle);
        s.done.push_back(ev);
        s.b0.push_back(lo);
        s.nb.push_back(hi - lo);
    }
    return s;
}

static void free_stream_set(const StreamSet &s) {
    for (std::size_t i = 0; i < s.streams.size(); i++) {
        check_cublas(cublasDestroy(s.cublas[i]), "cublasDestroy");
        CUDA_CHECK(cudaEventDestroy(s.done[i]));
        CUDA_CHECK(cudaStreamDestroy(s.streams[i]));
    }
}

// Enqueues one forward pass of the whole batch: slice i on stream i. The host
// only enqueues work here (every call is asynchronous), so it immediately
// moves on to the next slice while the GPU executes the previous ones.
static void enqueue_forward_streams(int version, const StreamSet &s, const Params &d, const GpuBuffers &b) {
    for (std::size_t i = 0; i < s.streams.size(); i++)
        gpu_forward_range(version, s.cublas[i], s.streams[i], d, b, s.b0[i], s.nb[i]);
}

// Uploads input + weights to the device.
static Params upload_params(const Params &h) {
    return Params{
        to_device(h.x, static_cast<std::size_t>(ROWS) * C),
        to_device(h.ln1_w, C),
        to_device(h.ln1_b, C),
        to_device(h.qkv_w, static_cast<std::size_t>(3) * C * C),
        to_device(h.attn_proj_w, C * C),
        to_device(h.ln2_w, C),
        to_device(h.ln2_b, C),
        to_device(h.ffn1_w, static_cast<std::size_t>(FFN) * C),
        to_device(h.ffn2_w, C * FFN)
    };
}

static void free_device_params(const Params &d) {
    float *params[] = {
        d.x, d.ln1_w, d.ln1_b, d.qkv_w, d.attn_proj_w,
        d.ln2_w, d.ln2_b, d.ffn1_w, d.ffn2_w
    };
    for (float *p: params) CUDA_CHECK(cudaFree(p));
}

// Copies the inputs to the device, times the GPU forward pass and copies
// the result back into `out` (ROWS*C floats). The timed region is the
// forward pass only (device input -> device output): allocation, the
// host<->device transfers and the warm-up pass are excluded.
static void run_gpu(int version, const Params &h, float *out) {
    Params d = upload_params(h);
    GpuBuffers b = make_gpu_buffers();

    cublasHandle_t cublas;
    cublasCreate(&cublas);

    // Warm-up (untimed).
    gpu_forward(version, cublas, d, b);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < GPU_REPS; i++) gpu_forward(version, cublas, d, b);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("GPU (preset %d): %.4f ms/forward pass (avg over %d)\n", version, ms / GPU_REPS, GPU_REPS);

    CUDA_CHECK(cudaMemcpy(out, b.resid2, static_cast<std::size_t>(ROWS) * C * sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    cublasDestroy(cublas);
    free_gpu_buffers(b);
    free_device_params(d);
}

// Same timed region as run_gpu (device input -> device output, transfers
// excluded), but each forward pass is split over `nstreams` streams.
// Timing uses a fork/join pattern with events: every stream waits for `start`
// (recorded on stream 0) before its first operation, and stream 0 waits for the
// `done` event of every other stream before recording `stop`, so the elapsed
// time between the two events covers the work of all streams.
static void run_gpu_streams(int version, int nstreams, const Params &h, float *out) {
    Params d = upload_params(h);
    GpuBuffers b = make_gpu_buffers();
    StreamSet s = make_stream_set(nstreams);

    // Warm-up (untimed): absorbs cuBLAS initialization of every handle.
    enqueue_forward_streams(version, s, d, b);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start, s.streams[0]));                      // fork
    for (int i = 1; i < nstreams; i++) CUDA_CHECK(cudaStreamWaitEvent(s.streams[i], start, 0));

    for (int r = 0; r < GPU_REPS; r++) enqueue_forward_streams(version, s, d, b);

    for (int i = 1; i < nstreams; i++) {                                    // join
        CUDA_CHECK(cudaEventRecord(s.done[i], s.streams[i]));
        CUDA_CHECK(cudaStreamWaitEvent(s.streams[0], s.done[i], 0));
    }
    CUDA_CHECK(cudaEventRecord(stop, s.streams[0]));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("GPU streams (preset %d, %d streams): %.4f ms/forward pass (avg over %d)\n",
           version, nstreams, ms / GPU_REPS, GPU_REPS);

    CUDA_CHECK(cudaMemcpy(out, b.resid2, static_cast<std::size_t>(ROWS) * C * sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    free_stream_set(s);
    free_gpu_buffers(b);
    free_device_params(d);
}

// Captures the multi-stream fork/join DAG into a CUDA Graph once, then replays
// it GPU_REPS times with cudaGraphLaunch (eliminating per-kernel CPU overhead).
static void run_gpu_graph(int version, int nstreams, const Params &h, float *out) {
    Params d = upload_params(h);
    GpuBuffers b = make_gpu_buffers();
    StreamSet s = make_stream_set(nstreams);

    // Warm-up (untimed): absorbs cuBLAS initialization before stream capture.
    enqueue_forward_streams(version, s, d, b);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t fork_ev;
    CUDA_CHECK(cudaEventCreateWithFlags(&fork_ev, cudaEventDisableTiming));

    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;
    CUDA_CHECK(cudaStreamBeginCapture(s.streams[0], cudaStreamCaptureModeGlobal));
    CUDA_CHECK(cudaEventRecord(fork_ev, s.streams[0]));
    for (int i = 1; i < nstreams; i++) {
        CUDA_CHECK(cudaStreamWaitEvent(s.streams[i], fork_ev, 0));
    }
    enqueue_forward_streams(version, s, d, b);
    for (int i = 1; i < nstreams; i++) {
        CUDA_CHECK(cudaEventRecord(s.done[i], s.streams[i]));
        CUDA_CHECK(cudaStreamWaitEvent(s.streams[0], s.done[i], 0));
    }
    CUDA_CHECK(cudaStreamEndCapture(s.streams[0], &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, 0));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaEventDestroy(fork_ev));

    // Untimed graph warm-up.
    CUDA_CHECK(cudaGraphLaunch(graph_exec, s.streams[0]));
    CUDA_CHECK(cudaStreamSynchronize(s.streams[0]));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, s.streams[0]));
    for (int r = 0; r < GPU_REPS; r++) {
        CUDA_CHECK(cudaGraphLaunch(graph_exec, s.streams[0]));
    }
    CUDA_CHECK(cudaEventRecord(stop, s.streams[0]));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("GPU graph (preset %d, %d streams): %.4f ms/forward pass (avg over %d)\n",
           version, nstreams, ms / GPU_REPS, GPU_REPS);

    CUDA_CHECK(cudaMemcpy(out, b.resid2, static_cast<std::size_t>(ROWS) * C * sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    free_stream_set(s);
    free_gpu_buffers(b);
    free_device_params(d);
}

// End-to-end time of one inference call, INCLUDING moving the activations:
// input x host->device before the forward pass and output device->host after.
// The weights are uploaded once beforehand and stay resident on the device
// (as in a real inference server), so they are not part of the timed region.
// Measured with the host clock, since this is the latency the caller sees.
//
//   nstreams == 0  synchronous baseline: pageable host memory, cudaMemcpy and
//                  the whole batch on the default stream. Transfers and compute
//                  are fully serialized and the host blocks on every copy.
//   nstreams >= 1  pinned host memory (cudaMallocHost) + cudaMemcpyAsync
//                  (Lecture 10: asynchronous transfers require page-locked
//                  memory). The batch is split into `nstreams` slices and each
//                  slice's H2D -> forward -> D2H is enqueued on its own stream
//                  (Lecture 10, slide 26), so the copies of one slice overlap
//                  with the computation of the others. nstreams == 1 isolates
//                  the effect of pinned memory without any overlap.
static void run_e2e(int version, int nstreams, const Params &h, float *out) {
    Params d = upload_params(h);
    GpuBuffers b = make_gpu_buffers();
    const std::size_t n_act = static_cast<std::size_t>(ROWS) * C;  // floats in x and in the output

    if (nstreams == 0) {
        cublasHandle_t cublas;
        check_cublas(cublasCreate(&cublas), "cublasCreate");
        auto one_pass = [&]() {
            CUDA_CHECK(cudaMemcpy(d.x, h.x, n_act * sizeof(float), cudaMemcpyHostToDevice));
            gpu_forward(version, cublas, d, b);
            CUDA_CHECK(cudaMemcpy(out, b.resid2, n_act * sizeof(float), cudaMemcpyDeviceToHost));
        };
        one_pass();  // warm-up (untimed)
        CUDA_CHECK(cudaDeviceSynchronize());

        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < GPU_REPS; r++) one_pass();
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("GPU end-to-end (preset %d, synchronous, pageable memory): %.4f ms/forward pass (avg over %d)\n",
               version, ms / GPU_REPS, GPU_REPS);
        check_cublas(cublasDestroy(cublas), "cublasDestroy");
    }
    else {
        float *h_x, *h_out;  // page-locked host buffers (allocation is synchronous: done before timing)
        CUDA_CHECK(cudaMallocHost(&h_x, n_act * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_out, n_act * sizeof(float)));
        std::copy_n(h.x, n_act, h_x);
        StreamSet s = make_stream_set(nstreams);

        auto one_pass = [&]() {
            // Breadth-first submission: enqueue all H2D copies, then compute,
            // then D2H copies so transfers and kernels overlap across streams.
            for (int i = 0; i < nstreams; i++) {
                const std::size_t off = static_cast<std::size_t>(s.b0[i]) * T * C;
                const std::size_t bytes = static_cast<std::size_t>(s.nb[i]) * T * C * sizeof(float);
                CUDA_CHECK(cudaMemcpyAsync(d.x + off, h_x + off, bytes, cudaMemcpyHostToDevice, s.streams[i]));
            }
            for (int i = 0; i < nstreams; i++) {
                gpu_forward_range(version, s.cublas[i], s.streams[i], d, b, s.b0[i], s.nb[i]);
            }
            for (int i = 0; i < nstreams; i++) {
                const std::size_t off = static_cast<std::size_t>(s.b0[i]) * T * C;
                const std::size_t bytes = static_cast<std::size_t>(s.nb[i]) * T * C * sizeof(float);
                CUDA_CHECK(cudaMemcpyAsync(h_out + off, b.resid2 + off, bytes, cudaMemcpyDeviceToHost, s.streams[i]));
            }
        };
        one_pass();  // warm-up (untimed)
        CUDA_CHECK(cudaDeviceSynchronize());

        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < GPU_REPS; r++) one_pass();
        CUDA_CHECK(cudaDeviceSynchronize());  // waits for every stream, including non-blocking ones
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("GPU end-to-end (preset %d, pinned memory, %d stream%s): %.4f ms/forward pass (avg over %d)\n",
               version, nstreams, nstreams == 1 ? "" : "s", ms / GPU_REPS, GPU_REPS);

        std::copy_n(h_out, n_act, out);
        free_stream_set(s);
        CUDA_CHECK(cudaFreeHost(h_x));
        CUDA_CHECK(cudaFreeHost(h_out));
    }

    free_gpu_buffers(b);
    free_device_params(d);
}

// ----------------------------------------------------------------------
// CPU reference chain: same ops, same order, same weights (reference.h),
// used both as the correctness oracle for the GPU pipeline and as the
// CPU baseline. Result written to `out` (ROWS*C floats).
// ----------------------------------------------------------------------
static void cpu_forward(const Params &h, float *out) {
    float *ln1_out = host_alloc(static_cast<std::size_t>(ROWS) * C);
    float *qkv = host_alloc(static_cast<std::size_t>(ROWS) * 3 * C);
    float *q = host_alloc(static_cast<std::size_t>(ROWS) * C);
    float *k = host_alloc(static_cast<std::size_t>(ROWS) * C);
    float *v = host_alloc(static_cast<std::size_t>(ROWS) * C);
    float *attn_out = host_alloc(static_cast<std::size_t>(ROWS) * C);
    float *attn_proj_out = host_alloc(static_cast<std::size_t>(ROWS) * C);
    float *resid1 = host_alloc(static_cast<std::size_t>(ROWS) * C);
    float *ln2_out = host_alloc(static_cast<std::size_t>(ROWS) * C);
    float *ffn1_out = host_alloc(static_cast<std::size_t>(ROWS) * FFN);
    float *gelu_out = host_alloc(static_cast<std::size_t>(ROWS) * FFN);
    float *ffn2_out = host_alloc(static_cast<std::size_t>(ROWS) * C);

    layernorm_forward_cpu(ln1_out, h.x, h.ln1_w, h.ln1_b, ROWS, C, EPS);
    linear_forward_cpu(qkv, ln1_out, h.qkv_w, ROWS, C, 3 * C);
    for (int r = 0; r < ROWS; r++) {
        std::copy_n(qkv + static_cast<std::size_t>(r) * 3 * C + 0 * C, C, q + static_cast<std::size_t>(r) * C);
        std::copy_n(qkv + static_cast<std::size_t>(r) * 3 * C + 1 * C, C, k + static_cast<std::size_t>(r) * C);
        std::copy_n(qkv + static_cast<std::size_t>(r) * 3 * C + 2 * C, C, v + static_cast<std::size_t>(r) * C);
    }
    attention_forward_cpu(attn_out, q, k, v, B, T, NH, HS);
    linear_forward_cpu(attn_proj_out, attn_out, h.attn_proj_w, ROWS, C, C);
    residual_forward_cpu(resid1, h.x, attn_proj_out, ROWS * C);
    layernorm_forward_cpu(ln2_out, resid1, h.ln2_w, h.ln2_b, ROWS, C, EPS);
    linear_forward_cpu(ffn1_out, ln2_out, h.ffn1_w, ROWS, C, FFN);
    gelu_forward_cpu(gelu_out, ffn1_out, ROWS * FFN);
    linear_forward_cpu(ffn2_out, gelu_out, h.ffn2_w, ROWS, FFN, C);
    residual_forward_cpu(out, resid1, ffn2_out, ROWS * C);

    float *all[] = {
        ln1_out, qkv, q, k, v, attn_out, attn_proj_out,
        resid1, ln2_out, ffn1_out, gelu_out, ffn2_out
    };
    for (float *p: all) std::free(p);
}

static void usage(const char *prog) {
    std::cerr << "Usage: " << prog << " [preset] [gpu|cpu|streams|e2e|graph] [nstreams]" << std::endl;
    std::exit(1);
}

int main(int argc, char **argv) {
    if (argc > 4) usage(argv[0]);
    const int version = (argc > 1) ? std::stoi(argv[1]) : 1;
    std::string device = (argc > 2) ? argv[2] : "gpu";
    std::transform(device.begin(), device.end(), device.begin(), ::tolower);
    if (device != "gpu" && device != "cpu" && device != "streams" && device != "e2e" && device != "graph") {
        usage(argv[0]);
    }

    // Number of streams (Phase 2 modes only). Each stream needs at least one
    // sequence, so there can be at most B of them.
    int nstreams = 4;
    if (argc > 3) {
        if (device != "streams" && device != "e2e" && device != "graph") usage(argv[0]);
        nstreams = std::stoi(argv[3]);
    }
    const int min_streams = (device == "e2e") ? 0 : 1;
    if (nstreams < min_streams || nstreams > B) {
        std::cerr << "nstreams must be between " << min_streams << " and B = " << B << std::endl;
        std::exit(1);
    }

    // Keep the pipeline inputs reproducible; the fixed seed is intentional.
    std::srand(1234); // NOLINT(cert-msc51-cpp)
    Params h = make_host_params();
    float *ref_out = host_alloc(static_cast<std::size_t>(ROWS) * C);
    int ok = 1;

    if (device == "cpu") {
        auto t0 = std::chrono::steady_clock::now();
        cpu_forward(h, ref_out);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("CPU: %.4f ms/forward pass\n", ms);
    }
    else {
        print_preset(version);  // also validates the preset number before any GPU work
        float *gpu_out = host_alloc(static_cast<std::size_t>(ROWS) * C);
        if (device == "streams") run_gpu_streams(version, nstreams, h, gpu_out);
        else if (device == "e2e") run_e2e(version, nstreams, h, gpu_out);
        else if (device == "graph") run_gpu_graph(version, nstreams, h, gpu_out);
        else run_gpu(version, h, gpu_out);

        // Correctness check against the CPU reference (untimed).
        // Looser tolerance than the per-kernel tests (1e-3/1e-4): floating-point
        // error compounds across ~10 chained ops here, so some growth in max
        // abs diff is expected and NOT itself a bug. If this fails by orders
        // of magnitude more than that, suspect the QKV split first.
        cpu_forward(h, ref_out);
        ok = check_tensor(gpu_out, ref_out, ROWS * C, 2e-2f, "block_forward (end-to-end)");
        std::free(gpu_out);
    }

    std::free(ref_out);
    free_host_params(h);
    return ok ? 0 : 1;
}
