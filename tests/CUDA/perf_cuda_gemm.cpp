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

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_gemm(13, 17, 31, false);
        perf_gemm(128, 256, 128);
        perf_gemm(256, 512, 256);
        perf_gemm(512, 512, 512);
        perf_gemm(1000, 1000, 1000);
    });
}

} // namespace perf_cuda_gemm

int main()
{
    return perf_cuda_gemm::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
