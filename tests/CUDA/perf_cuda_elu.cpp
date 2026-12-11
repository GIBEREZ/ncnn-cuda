// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_elu {

static void perf_elu(const ncnn::Mat& a, float alpha)
{
    ncnn::ParamDict pd;
    pd.set(0, alpha);

    std::vector<ncnn::Mat> weights;

    perf_layer("ELU", pd, weights, a, "alpha=%.2f", alpha);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_elu(layer_perf::make_input(ncnn::Mat(56, 56, 64), 1.f, -0.5f), 0.1f);
        perf_elu(layer_perf::make_input(ncnn::Mat(28, 28, 128), 1.f, -0.5f), 1.f);
        perf_elu(layer_perf::make_input(ncnn::Mat(56, 56, 64)), 0.1f);
        perf_elu(layer_perf::make_input(ncnn::Mat(257)), 1.f);
        perf_elu(layer_perf::make_input(ncnn::Mat(100000)), 1.f);
    });
}

} // namespace perf_cuda_elu

int main()
{
    return perf_cuda_elu::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
