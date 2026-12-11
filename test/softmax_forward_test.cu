#include <cstdio>
#include <cstddef>
#include <cstdlib>
#include <vector>
#include <gtest/gtest.h>

#include "project.h"
#include "rng.h"
#include "reference.h"

static void softmax_forward_test(const int version) {
    constexpr int B = 8, T = 128, NH = 4; // matches the assignment's reference model (Section 4)
    constexpr int rows = B * NH * T;
    constexpr int C = T;
    constexpr int N = rows * C;
    // Keep the test inputs reproducible; the fixed seed is intentional.
    std::srand(1234); // NOLINT(cert-msc51-cpp)

    auto* h_inp = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_out = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_ref = static_cast<float*>(std::malloc(N * sizeof(float)));
    fill_random(h_inp, N, -3.0f, 3.0f);
    softmax_forward_cpu(h_ref, h_inp, rows, C);

    float *d_inp, *d_out;
    CUDA_CHECK(cudaMalloc(&d_inp, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_inp, h_inp, N * sizeof(float), cudaMemcpyHostToDevice));

    softmax_forward(version, d_out, d_inp, rows, C);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(check_tensor(h_out, h_ref, N, 1e-3f, "softmax_forward"));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    constexpr int reps = 50;
    cudaEventRecord(start);
    for (int i = 0; i < reps; i++)
        softmax_forward(version, d_out, d_inp, rows, C);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("version %d: %.4f ms/launch (avg over %d)\n", version, ms / static_cast<float>(reps), reps);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    std::free(h_inp); std::free(h_out); std::free(h_ref);
    CUDA_CHECK(cudaFree(d_inp)); CUDA_CHECK(cudaFree(d_out));
}

static void softmax_forward_streams_test(const int version, const int nstreams) {
    constexpr int B = 8, T = 128, NH = 4;
    constexpr int rows = B * NH * T;
    constexpr int C = T;
    constexpr int N = rows * C;
    std::srand(1234); // NOLINT(cert-msc51-cpp)

    float *h_inp, *h_out;
    CUDA_CHECK(cudaMallocHost(&h_inp, N * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h_out, N * sizeof(float)));
    auto* h_ref = static_cast<float*>(std::malloc(N * sizeof(float)));
    fill_random(h_inp, N, -3.0f, 3.0f);
    softmax_forward_cpu(h_ref, h_inp, rows, C);

    float *d_inp, *d_out;
    CUDA_CHECK(cudaMalloc(&d_inp, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));

    std::vector<cudaStream_t> streams(nstreams);
    std::vector<cudaEvent_t> done(nstreams);
    for (int i = 0; i < nstreams; i++) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming));
    }

    for (int i = 0; i < nstreams; i++) {
        const int row_lo = rows * i / nstreams;
        const int slice_rows = rows * (i + 1) / nstreams - row_lo;
        const std::size_t off = static_cast<std::size_t>(row_lo) * C;
        const std::size_t count = static_cast<std::size_t>(slice_rows) * C;
        CUDA_CHECK(cudaMemcpyAsync(d_inp + off, h_inp + off, count * sizeof(float),
                                   cudaMemcpyHostToDevice, streams[i]));
        softmax_forward(version, d_out + off, d_inp + off, slice_rows, C, streams[i]);
        CUDA_CHECK(cudaMemcpyAsync(h_out + off, d_out + off, count * sizeof(float),
                                   cudaMemcpyDeviceToHost, streams[i]));
    }
    for (int i = 0; i < nstreams; i++) CUDA_CHECK(cudaStreamSynchronize(streams[i]));
    EXPECT_TRUE(check_tensor(h_out, h_ref, N, 1e-3f, "softmax_forward (streams)"));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    constexpr int reps = 50;

    CUDA_CHECK(cudaEventRecord(start, streams[0]));
    for (int i = 1; i < nstreams; i++) CUDA_CHECK(cudaStreamWaitEvent(streams[i], start, 0));
    for (int r = 0; r < reps; r++) {
        for (int i = 0; i < nstreams; i++) {
            const int row_lo = rows * i / nstreams;
            const int slice_rows = rows * (i + 1) / nstreams - row_lo;
            const std::size_t off = static_cast<std::size_t>(row_lo) * C;
            softmax_forward(version, d_out + off, d_inp + off, slice_rows, C, streams[i]);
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
    CUDA_CHECK(cudaFreeHost(h_inp));
    CUDA_CHECK(cudaFreeHost(h_out));
    std::free(h_ref);
    CUDA_CHECK(cudaFree(d_inp));
    CUDA_CHECK(cudaFree(d_out));
}


TEST(SoftmaxForward, V1) {
    constexpr auto version = 1;
    softmax_forward_test(version);
}

TEST(SoftmaxForward, V1Streams) {
    constexpr auto version = 1;
    constexpr int nstreams = 4;
    softmax_forward_streams_test(version, nstreams);
}

TEST(SoftmaxForward, V2) {
    constexpr auto version = 2;
    softmax_forward_test(version);
}

TEST(SoftmaxForward, V2Streams) {
    constexpr auto version = 2;
    constexpr int nstreams = 4;
    softmax_forward_streams_test(version, nstreams);
}

TEST(SoftmaxForward, V3) {
    constexpr auto version = 3;
    softmax_forward_test(version);
}

TEST(SoftmaxForward, V3Streams) {
    constexpr auto version = 3;
    constexpr int nstreams = 4;
    softmax_forward_streams_test(version, nstreams);
}
