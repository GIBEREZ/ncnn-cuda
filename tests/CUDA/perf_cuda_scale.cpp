// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_scale {

static void perf_scale(const ncnn::Mat& a, int with_bias)
{
    const int scale_data_size = a.dims == 1 ? a.w : a.c;

    ncnn::ParamDict pd;
    pd.set(0, scale_data_size);
    pd.set(1, with_bias);

    std::vector<ncnn::Mat> weights(with_bias ? 2 : 1);
    weights[0] = layer_perf::make_input(ncnn::Mat(scale_data_size), 0.015625f, 0.125f);
    if (with_bias)
        weights[1] = layer_perf::make_input(ncnn::Mat(scale_data_size), 0.015625f, 0.25f, 31);

    perf_layer("Scale", pd, weights, a, "bias=%d", with_bias);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_scale(layer_perf::make_input(ncnn::Mat(56, 56, 64)), 0);
        perf_scale(layer_perf::make_input(ncnn::Mat(56, 56, 64)), 1);
        perf_scale(layer_perf::make_input(ncnn::Mat(28, 28, 128)), 1);
        perf_scale(layer_perf::make_input(ncnn::Mat(14, 14, 256)), 1);
        perf_scale(layer_perf::make_input(ncnn::Mat(257)), 1);
        perf_scale(layer_perf::make_input(ncnn::Mat(100000)), 1);
    });
}

} // namespace perf_cuda_scale

int main()
{
    return perf_cuda_scale::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
