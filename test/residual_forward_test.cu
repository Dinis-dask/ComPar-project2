#include <cstdio>
#include <cstdlib>
#include <vector>
#include <gtest/gtest.h>

#include "project.h"
#include "rng.h"
#include "reference.h"

static void residual_forward_test(const int version) {
    constexpr int N = 1 << 20;
    // Keep the test inputs reproducible; the fixed seed is intentional.
    std::srand(1234); // NOLINT(cert-msc51-cpp)

    auto* h_a = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_b = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_out = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_ref = static_cast<float*>(std::malloc(N * sizeof(float)));
    fill_random(h_a, N, -2.0f, 2.0f);
    fill_random(h_b, N, -2.0f, 2.0f);
    residual_forward_cpu(h_ref, h_a, h_b, N);

    float *d_a, *d_b, *d_out;
    CUDA_CHECK(cudaMalloc(&d_a, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, N * sizeof(float), cudaMemcpyHostToDevice));

    residual_forward(version, d_out, d_a, d_b, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(check_tensor(h_out, h_ref, N, 1e-4f, "residual_forward"));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    constexpr int reps = 100;
    cudaEventRecord(start);
    for (int i = 0; i < reps; i++)
        residual_forward(version, d_out, d_a, d_b, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("version %d: %.4f ms/launch (avg over %d)\n", version, ms / static_cast<float>(reps), reps);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    std::free(h_a); std::free(h_b); std::free(h_out); std::free(h_ref);
    CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b)); CUDA_CHECK(cudaFree(d_out));
}

static void residual_forward_streams_test(const int version, const int nstreams) {
    constexpr int N = 1 << 20;
    std::srand(1234); // NOLINT(cert-msc51-cpp)

    float *h_a, *h_b, *h_out;
    CUDA_CHECK(cudaMallocHost(&h_a, N * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h_b, N * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h_out, N * sizeof(float)));
    auto* h_ref = static_cast<float*>(std::malloc(N * sizeof(float)));
    fill_random(h_a, N, -2.0f, 2.0f);
    fill_random(h_b, N, -2.0f, 2.0f);
    residual_forward_cpu(h_ref, h_a, h_b, N);

    float *d_a, *d_b, *d_out;
    CUDA_CHECK(cudaMalloc(&d_a, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));

    std::vector<cudaStream_t> streams(nstreams);
    std::vector<cudaEvent_t> done(nstreams);
    for (int i = 0; i < nstreams; i++) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming));
    }

    for (int i = 0; i < nstreams; i++) {
        const int lo = N * i / nstreams;
        const int count = N * (i + 1) / nstreams - lo;
        CUDA_CHECK(cudaMemcpyAsync(d_a + lo, h_a + lo, count * sizeof(float),
                                   cudaMemcpyHostToDevice, streams[i]));
        CUDA_CHECK(cudaMemcpyAsync(d_b + lo, h_b + lo, count * sizeof(float),
                                   cudaMemcpyHostToDevice, streams[i]));
        residual_forward(version, d_out + lo, d_a + lo, d_b + lo, count, streams[i]);
        CUDA_CHECK(cudaMemcpyAsync(h_out + lo, d_out + lo, count * sizeof(float),
                                   cudaMemcpyDeviceToHost, streams[i]));
    }
    for (int i = 0; i < nstreams; i++) CUDA_CHECK(cudaStreamSynchronize(streams[i]));
    EXPECT_TRUE(check_tensor(h_out, h_ref, N, 1e-4f, "residual_forward (streams)"));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    constexpr int reps = 100;

    CUDA_CHECK(cudaEventRecord(start, streams[0]));
    for (int i = 1; i < nstreams; i++) CUDA_CHECK(cudaStreamWaitEvent(streams[i], start, 0));
    for (int r = 0; r < reps; r++) {
        for (int i = 0; i < nstreams; i++) {
            const int lo = N * i / nstreams;
            const int count = N * (i + 1) / nstreams - lo;
            residual_forward(version, d_out + lo, d_a + lo, d_b + lo, count, streams[i]);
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
    CUDA_CHECK(cudaFreeHost(h_a));
    CUDA_CHECK(cudaFreeHost(h_b));
    CUDA_CHECK(cudaFreeHost(h_out));
    std::free(h_ref);
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_out));
}


TEST(ResidualForward, V1) {
    auto version = 1;
    residual_forward_test(version);
}

TEST(ResidualForward, V1Streams) {
    constexpr auto version = 1;
    constexpr int nstreams = 4;
    residual_forward_streams_test(version, nstreams);
}

TEST(ResidualForward, V2) {
    constexpr auto version = 2;
    residual_forward_test(version);
}

TEST(ResidualForward, V2Streams) {
    constexpr auto version = 2;
    constexpr int nstreams = 4;
    residual_forward_streams_test(version, nstreams);
}

TEST(ResidualForward, V2NonMultipleOf4) {
    for (const int N : {1, 3, 5, 1027}) {
        std::srand(1234); // NOLINT(cert-msc51-cpp)
        std::vector<float> h_a(N), h_b(N), h_out(N), h_ref(N);
        fill_random(h_a.data(), N, -2.0f, 2.0f);
        fill_random(h_b.data(), N, -2.0f, 2.0f);
        residual_forward_cpu(h_ref.data(), h_a.data(), h_b.data(), N);

        float *d_a, *d_b, *d_out;
        CUDA_CHECK(cudaMalloc(&d_a, N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_b, N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), N * sizeof(float), cudaMemcpyHostToDevice));

        residual_forward(2, d_out, d_a, d_b, N);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
        EXPECT_TRUE(check_tensor(h_out.data(), h_ref.data(), N, 1e-4f, "residual_forward v2 (tail)"));

        CUDA_CHECK(cudaFree(d_a));
        CUDA_CHECK(cudaFree(d_b));
        CUDA_CHECK(cudaFree(d_out));
    }
}

