// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_gemm {

static void perf_gemm(int M, int N, int K, bool constant_b = true)
{
    ncnn::ParamDict pd;
    pd.set(3, 1); // transB
    pd.set(5, constant_b ? 1 : 0);
    pd.set(8, N);
    pd.set(9, K);
    pd.set(10, 0);

    std::vector<ncnn::Mat> inputs(1);
    inputs[0] = layer_perf::make_input(ncnn::Mat(K, M));
    std::vector<ncnn::Mat> weights;
    ncnn::Mat b = layer_perf::make_input(ncnn::Mat(K, N), 0.015625f, 0.f, 31);
    if (constant_b) weights.push_back(b);
    else inputs.push_back(b);

    perf_layer("Gemm", pd, weights, inputs, 1, "M=%d N=%d K=%d transB=1 constantB=%d", M, N, K, (int)constant_b);
}

#if NCNN_INT8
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
        weights.push_back(layer_perf::make_input(ncnn::Mat(N, 1), 0.125f, 0.f, 31));
    ncnn::Mat scale(1);
    scale[0] = 127.f;
    weights.push_back(scale);

    const ncnn::Mat a = layer_perf::make_input(ncnn::Mat(K, M), 0.875f, 0.013f, 11);
    perf_layer("Gemm", pd, weights, a, "W8A8 M=%d N=%d K=%d transB=1 constantB=1 bias=%d B_scale=127", M, N, K, (int)bias);
}
#endif // NCNN_INT8

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_gemm(13, 17, 31, false);
        perf_gemm(128, 256, 128);
        perf_gemm(256, 512, 256);
        perf_gemm(512, 512, 512);
        perf_gemm(1000, 1000, 1000);
#if NCNN_INT8
        const layer_perf::Precision precision = layer_perf::current_precision();
        if (precision == layer_perf::Precision::fp16 || precision == layer_perf::Precision::bf16)
        {
            perf_gemm_w8a8(1, 5376, 5120, false);
            perf_gemm_w8a8(8, 5376, 5120, true);
            perf_gemm_w8a8(32, 10240, 5120, false);
            perf_gemm_w8a8(64, 1024, 1024, false);
            perf_gemm_w8a8(128, 512, 512, true);
            perf_gemm_w8a8(5, 37, 67, true);
        }
#endif // NCNN_INT8
    });
}

} // namespace perf_cuda_gemm

int main()
{
    return perf_cuda_gemm::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
