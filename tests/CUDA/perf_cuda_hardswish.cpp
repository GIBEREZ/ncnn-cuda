// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_hardswish {

static void perf_hardswish(const ncnn::Mat& a, float alpha, float beta)
{
    ncnn::ParamDict pd;
    pd.set(0, alpha);
    pd.set(1, beta);

    std::vector<ncnn::Mat> weights;

    perf_layer("HardSwish", pd, weights, a, "alpha=%.2f beta=%.2f", alpha, beta);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_hardswish(layer_perf::make_input(ncnn::Mat(56, 56, 64), 4.f), 0.2f, 0.5f);
        perf_hardswish(layer_perf::make_input(ncnn::Mat(28, 28, 128), 4.f), 0.2f, 0.5f);
        perf_hardswish(layer_perf::make_input(ncnn::Mat(56, 56, 64), 4.f), 0.166667f, 0.5f);
        perf_hardswish(layer_perf::make_input(ncnn::Mat(257), 4.f), 0.2f, 0.5f);
        perf_hardswish(layer_perf::make_input(ncnn::Mat(100000), 4.f), 0.2f, 0.5f);
    });
}

} // namespace perf_cuda_hardswish

int main()
{
    return perf_cuda_hardswish::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
