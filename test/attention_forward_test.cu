#include <cstdio>
#include <cstddef>
#include <cstdlib>
#include <vector>
#include <gtest/gtest.h>

#include "project.h"
#include "rng.h"
#include "reference.h"

static void attention_forward_test(const int version) {
    constexpr int B = 8;
    constexpr int T = 128;
    constexpr int NH = 4;
    constexpr int HS = 64; // C = 256, matches the assignment's reference model
    constexpr int C = NH * HS;
    constexpr int N = B * T * C;
    // Keep the test inputs reproducible; the fixed seed is intentional.
    std::srand(1234); // NOLINT(cert-msc51-cpp)

    auto* h_q = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_k = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_v = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_out = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_ref = static_cast<float*>(std::malloc(N * sizeof(float)));
    fill_random(h_q, N, -1.0f, 1.0f);
    fill_random(h_k, N, -1.0f, 1.0f);
    fill_random(h_v, N, -1.0f, 1.0f);
    attention_forward_cpu(h_ref, h_q, h_k, h_v, B, T, NH, HS);

    float *d_q, *d_k, *d_v, *d_out;
    CUDA_CHECK(cudaMalloc(&d_q, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v, N * sizeof(float), cudaMemcpyHostToDevice));

    attention_forward(version, d_out, d_q, d_k, d_v, B, T, NH, HS);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(check_tensor(h_out, h_ref, N, 1e-3f, "attention_forward"));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    constexpr int reps = 20;
    cudaEventRecord(start);
    for (int i = 0; i < reps; i++)
        attention_forward(version, d_out, d_q, d_k, d_v, B, T, NH, HS);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("version %d: %.4f ms/launch (avg over %d)\n", version, ms / static_cast<float>(reps), reps);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    std::free(h_q); std::free(h_k); std::free(h_v); std::free(h_out); std::free(h_ref);
    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_k)); CUDA_CHECK(cudaFree(d_v)); CUDA_CHECK(cudaFree(d_out));
}

static void attention_forward_streams_test(const int version, const int nstreams) {
    constexpr int B = 8;
    constexpr int T = 128;
    constexpr int NH = 4;
    constexpr int HS = 64;
    constexpr int C = NH * HS;
    constexpr int N = B * T * C;
    std::srand(1234); // NOLINT(cert-msc51-cpp)

    float *h_q, *h_k, *h_v, *h_out;
    CUDA_CHECK(cudaMallocHost(&h_q, N * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h_k, N * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h_v, N * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h_out, N * sizeof(float)));
    auto* h_ref = static_cast<float*>(std::malloc(N * sizeof(float)));
    fill_random(h_q, N, -1.0f, 1.0f);
    fill_random(h_k, N, -1.0f, 1.0f);
    fill_random(h_v, N, -1.0f, 1.0f);
    attention_forward_cpu(h_ref, h_q, h_k, h_v, B, T, NH, HS);

    float *d_q, *d_k, *d_v, *d_out;
    CUDA_CHECK(cudaMalloc(&d_q, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));

    std::vector<cudaStream_t> streams(nstreams);
    std::vector<cudaEvent_t> done(nstreams);
    for (int i = 0; i < nstreams; i++) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming));
    }

    for (int i = 0; i < nstreams; i++) {
        const int b_lo = B * i / nstreams;
        const int slice_B = B * (i + 1) / nstreams - b_lo;
        const std::size_t off = static_cast<std::size_t>(b_lo) * T * C;
        const std::size_t count = static_cast<std::size_t>(slice_B) * T * C;
        CUDA_CHECK(cudaMemcpyAsync(d_q + off, h_q + off, count * sizeof(float),
                                   cudaMemcpyHostToDevice, streams[i]));
        CUDA_CHECK(cudaMemcpyAsync(d_k + off, h_k + off, count * sizeof(float),
                                   cudaMemcpyHostToDevice, streams[i]));
        CUDA_CHECK(cudaMemcpyAsync(d_v + off, h_v + off, count * sizeof(float),
                                   cudaMemcpyHostToDevice, streams[i]));
        attention_forward(version, d_out + off, d_q + off, d_k + off, d_v + off,
                          slice_B, T, NH, HS, streams[i]);
        CUDA_CHECK(cudaMemcpyAsync(h_out + off, d_out + off, count * sizeof(float),
                                   cudaMemcpyDeviceToHost, streams[i]));
    }
    for (int i = 0; i < nstreams; i++) CUDA_CHECK(cudaStreamSynchronize(streams[i]));
    EXPECT_TRUE(check_tensor(h_out, h_ref, N, 1e-3f, "attention_forward (streams)"));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    constexpr int reps = 20;

    CUDA_CHECK(cudaEventRecord(start, streams[0]));
    for (int i = 1; i < nstreams; i++) CUDA_CHECK(cudaStreamWaitEvent(streams[i], start, 0));
    for (int r = 0; r < reps; r++) {
        for (int i = 0; i < nstreams; i++) {
            const int b_lo = B * i / nstreams;
            const int slice_B = B * (i + 1) / nstreams - b_lo;
            const std::size_t off = static_cast<std::size_t>(b_lo) * T * C;
            attention_forward(version, d_out + off, d_q + off, d_k + off, d_v + off,
                              slice_B, T, NH, HS, streams[i]);
        }
    }
    for (int i = 1; i < nstreams; i++) {
        CUDA_CHECK(cudaEventRecord(done[i], streams[i]));
        CUDA_CHECK(cudaStreamWaitEvent(streams[0], done[i], 0));
    }
    CUDA_CHECK(cudaEventRecord(stop, streams[0]));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("version %d (%d streams): %.4f ms/launch (avg over %d)\n",
           version, nstreams, ms / static_cast<float>(reps), reps);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    for (int i = 0; i < nstreams; i++) {
        CUDA_CHECK(cudaEventDestroy(done[i]));
        CUDA_CHECK(cudaStreamDestroy(streams[i]));
    }
    CUDA_CHECK(cudaFreeHost(h_q));
    CUDA_CHECK(cudaFreeHost(h_k));
    CUDA_CHECK(cudaFreeHost(h_v));
    CUDA_CHECK(cudaFreeHost(h_out));
    std::free(h_ref);
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_out));
}


TEST(AttentionForward, V1) {
    constexpr auto version = 1;
    attention_forward_test(version);
}

TEST(AttentionForward, V1Streams) {
    constexpr auto version = 1;
    constexpr int nstreams = 4;
    attention_forward_streams_test(version, nstreams);
}

TEST(AttentionForward, V2) {
    constexpr auto version = 2;
    attention_forward_test(version);
}

TEST(AttentionForward, V2Streams) {
    constexpr auto version = 2;
    constexpr int nstreams = 4;
    attention_forward_streams_test(version, nstreams);
}

TEST(AttentionForward, V3) {
    constexpr auto version = 3;
    attention_forward_test(version);
}

TEST(AttentionForward, V3Streams) {
    constexpr auto version = 3;
    constexpr int nstreams = 4;
    attention_forward_streams_test(version, nstreams);
}
