// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_prelu {

static void perf_prelu(const ncnn::Mat& a, int num_slope)
{
    ncnn::ParamDict pd;
    pd.set(0, num_slope);

    std::vector<ncnn::Mat> weights(1);
    weights[0] = layer_perf::make_input(ncnn::Mat(num_slope), 0.015625f, 0.25f);

    perf_layer("PReLU", pd, weights, a, "slopes=%d", num_slope);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_prelu(layer_perf::make_input(ncnn::Mat(56, 56, 64), 1.f, -0.5f), 64);
        perf_prelu(layer_perf::make_input(ncnn::Mat(28, 28, 128), 1.f, -0.5f), 1);
        perf_prelu(layer_perf::make_input(ncnn::Mat(14, 14, 256), 1.f, -0.5f), 256);
        perf_prelu(layer_perf::make_input(ncnn::Mat(257), 1.f, -0.5f), 1);
        perf_prelu(layer_perf::make_input(ncnn::Mat(100000), 1.f, -0.5f), 1);
    });
}

} // namespace perf_cuda_prelu

int main()
{
    return perf_cuda_prelu::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
