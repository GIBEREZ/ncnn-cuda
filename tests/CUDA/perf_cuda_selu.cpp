// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_selu {

static void perf_selu(const ncnn::Mat& a, float alpha, float lambda)
{
    ncnn::ParamDict pd;
    pd.set(0, alpha);
    pd.set(1, lambda);

    std::vector<ncnn::Mat> weights;

    perf_layer("SELU", pd, weights, a, "alpha=%.6f lambda=%.6f", alpha, lambda);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_selu(layer_perf::make_input(ncnn::Mat(56, 56, 64)), 1.67326324f, 1.05070099f);
        perf_selu(layer_perf::make_input(ncnn::Mat(28, 28, 128)), 1.67326324f, 1.05070099f);
        perf_selu(layer_perf::make_input(ncnn::Mat(257)), 1.67326324f, 1.05070099f);
        perf_selu(layer_perf::make_input(ncnn::Mat(100000)), 1.67326324f, 1.05070099f);
    });
}

} // namespace perf_cuda_selu

int main()
{
    return perf_cuda_selu::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
