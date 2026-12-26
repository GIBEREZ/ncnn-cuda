// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_gemm {

using namespace cuda_test;

extern const char layer[] = "Gemm";

static void perf_gemm(int M, int N, int K, bool constant_b = true)
{
    ncnn::ParamDict pd;
    pd.set(3, 1); // transB
    pd.set(5, constant_b ? 1 : 0);
    pd.set(8, N);
    pd.set(9, K);
    pd.set(10, 0);

    std::vector<ncnn::Mat> inputs(1);
    inputs[0] = make_input(ncnn::Mat(K, M));
    std::vector<ncnn::Mat> weights;
    ncnn::Mat b = make_input(ncnn::Mat(K, N), 0.015625f, 0.f, 31);
    if (constant_b) weights.push_back(b);
    else inputs.push_back(b);

    perf_layer(layer, pd, weights, inputs, 1, "M=%d N=%d K=%d transB=1 constantB=%d", M, N, K, (int)constant_b);
}

// Preserve the logical operands of vkdnn's column-major tests/bf16_gemm_bench.cpp
// when filling row-major ncnn matrices. The harness handles storage conversion.
static ncnn::Mat make_vkdnn_input(int w, int h, unsigned state)
{
    ncnn::Mat m(w, h);
    if (m.empty())
        return m;

    for (int x = 0; x < w; x++)
    {
        for (int y = 0; y < h; y++)
        {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            m.row(y)[x] = ((int)(state >> 8) - 8388608) * (1.f / 8388608);
        }
    }
    return m;
}

static void perf_gemm_vkdnn(int M, int N, int K, bool trans_a, bool trans_b, int source_batch = 1)
{
    ncnn::ParamDict pd;
    pd.set(1, 0.f); // beta
    pd.set(2, (int)trans_a);
    pd.set(3, (int)trans_b);

    std::vector<ncnn::Mat> inputs(2);
    inputs[0] = make_vkdnn_input(trans_a ? M : K, trans_a ? K : M, 0x12345678u);
    inputs[1] = make_vkdnn_input(trans_b ? K : N, trans_b ? N : K, 0x87654321u);

    // Gemm operates on one matrix pair. BF16 follows ncnn's BF16 output convention.
    perf_layer(layer, pd, std::vector<ncnn::Mat>(), inputs, 1, "vkdnn M=%d N=%d K=%d transA=%d transB=%d batch=1 source_batch=%d", M, N, K, (int)trans_a, (int)trans_b, source_batch);
}

static void perf_gemm_bf16_constant(int M, int N, int K, bool bias)
{
    ncnn::ParamDict pd;
    pd.set(3, 1);
    pd.set(5, 1);
    pd.set(6, 1);
    pd.set(8, N);
    pd.set(9, K);
    pd.set(10, bias ? 4 : -1);

    // Use the same mixed-exponent weights for every M, including zeros and outliers.
    ncnn::Mat b(K, N);
    unsigned state = 7767517u;
    for (int i = 0; i < N * K; i++)
    {
        state = state * 1664525u + 1013904223u;
        const int value = (int)(state >> 24) - 128;
        b[i] = value * ((state & 0x1f0000u) == 0 ? 1.f / 1048576 : 1.f / 4096);
    }

    std::vector<ncnn::Mat> weights(1, b);
    if (bias)
        weights.push_back(make_input(ncnn::Mat(N, 1), 0.015625f, 0.f, 31));
    const ncnn::Mat a = make_input(ncnn::Mat(K, M));
    perf_layer(layer, pd, weights, a, "BF16 constant M=%d N=%d K=%d transB=1 constantB=1 bias=%d", M, N, K, (int)bias);
}

static void perf_gemm_w8a8(int M, int N, int K, bool bias)
{
    ncnn::ParamDict pd;
    pd.set(3, 1); // transB
    pd.set(5, 1); // constantB
    pd.set(6, 1); // constantC
    pd.set(8, N);
    pd.set(9, K);
    pd.set(10, bias ? 4 : -1);
    pd.set(18, 2);

    ncnn::Mat b(K, N, (size_t)1u);
    unsigned state = 7767517u;
    for (int j = 0; j < N; ++j)
    {
        signed char* row = b.row<signed char>(j);
        for (int k = 0; k < K; ++k)
        {
            state = state * 1664525u + 1013904223u;
            row[k] = (signed char)((int)((state >> 16) % 255u) - 127);
        }
    }

    std::vector<ncnn::Mat> weights(1, b);
    // Vulkan stores C in the activation precision. These FP32 values are exact in both formats.
    if (bias)
        weights.push_back(make_input(ncnn::Mat(N, 1), 0.125f, 0.f, 31));
    ncnn::Mat scale(1);
    scale[0] = 127.f;
    weights.push_back(scale);

    const ncnn::Mat a = make_input(ncnn::Mat(K, M), 0.875f, 0.013f, 11);
    perf_layer(layer, pd, weights, a, "W8A8 M=%d N=%d K=%d transB=1 constantB=1 bias=%d B_scale=127", M, N, K, (int)bias);
}

int run()
{
    const Precision precision = current_precision();
    if (precision == Precision::int8)
    {
        perf_gemm_w8a8(5, 37, 67, true);
        perf_gemm_w8a8(128, 512, 512, false);
        return 0;
    }

    perf_gemm(13, 17, 31, false);
    perf_gemm(128, 256, 128);
    perf_gemm(256, 512, 256);
    perf_gemm(512, 512, 512);
    perf_gemm(1000, 1000, 1000);
    if (precision == Precision::fp32 || precision == Precision::bf16)
    {
        for (int size = 256; size <= 4096; size *= 2)
            perf_gemm_vkdnn(size, size, size, false, false);
        perf_gemm_vkdnn(4096, 1024, 2048, false, false);
        perf_gemm_vkdnn(2048, 4096, 1024, true, false);
        perf_gemm_vkdnn(2048, 1024, 4096, false, true);

        // First matrix pair of each strided batch, not a batch-50 timing.
        perf_gemm_vkdnn(50, 256, 256, false, true, 50);
        perf_gemm_vkdnn(256, 256, 50, true, false, 50);
    }
    if (precision == Precision::bf16)
    {
        perf_gemm_bf16_constant(1, 4096, 2048, false);
        perf_gemm_bf16_constant(8, 4096, 2048, false);
        perf_gemm_bf16_constant(17, 1024, 1024, true);
        perf_gemm_bf16_constant(64, 1024, 1024, false);
        perf_gemm_bf16_constant(257, 1024, 1024, false);
        for (int m : {128, 512})
        {
            perf_gemm_bf16_constant(m, 3072, 1024, false);
            perf_gemm_bf16_constant(m, 3584, 1024, false);
            perf_gemm_bf16_constant(m, 2048, 6144, false);
            perf_gemm_bf16_constant(m, 12288, 2048, false);
        }
    }
    if (int8_enabled() && (precision == Precision::fp16 || precision == Precision::bf16))
    {
        perf_gemm_w8a8(1, 5376, 5120, false);
        perf_gemm_w8a8(8, 5376, 5120, true);
        perf_gemm_w8a8(32, 10240, 5120, false);
        perf_gemm_w8a8(64, 1024, 1024, false);
        perf_gemm_w8a8(128, 512, 512, true);
        perf_gemm_w8a8(5, 37, 67, true);
    }
    return 0;
}

} // namespace perf_cuda_gemm
#endif // NCNN_CUDA
