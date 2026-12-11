// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_bias {

static void perf_bias(const ncnn::Mat& a)
{
    ncnn::ParamDict pd;
    pd.set(0, a.c);

    std::vector<ncnn::Mat> weights(1);
    weights[0] = layer_perf::make_input(ncnn::Mat(a.c), 0.015625f, 0.125f);

    perf_layer("Bias", pd, weights, a, nullptr);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_bias(layer_perf::make_input(ncnn::Mat(56, 56, 64)));
        perf_bias(layer_perf::make_input(ncnn::Mat(28, 28, 128)));
        perf_bias(layer_perf::make_input(ncnn::Mat(14, 14, 256)));
        perf_bias(layer_perf::make_input(ncnn::Mat(257)));
        perf_bias(layer_perf::make_input(ncnn::Mat(100000)));
    });
}

} // namespace perf_cuda_bias

int main()
{
    return perf_cuda_bias::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
