// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_exp {

static void perf_exp(const ncnn::Mat& a, float base, float scale, float shift)
{
    ncnn::ParamDict pd;
    pd.set(0, base);
    pd.set(1, scale);
    pd.set(2, shift);

    std::vector<ncnn::Mat> weights;

    perf_layer("Exp", pd, weights, a, "base=%.1f scale=%.1f shift=%.1f", base, scale, shift);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_exp(layer_perf::make_input(ncnn::Mat(56, 56, 64)), -1.f, 1.f, 0.f);
        perf_exp(layer_perf::make_input(ncnn::Mat(28, 28, 128)), -1.f, 1.f, 0.f);
        perf_exp(layer_perf::make_input(ncnn::Mat(56, 56, 64)), 2.f, 0.5f, -1.f);
        perf_exp(layer_perf::make_input(ncnn::Mat(257)), -1.f, 1.f, 0.f);
        perf_exp(layer_perf::make_input(ncnn::Mat(100000)), -1.f, 1.f, 0.f);
    });
}

} // namespace perf_cuda_exp

int main()
{
    return perf_cuda_exp::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
