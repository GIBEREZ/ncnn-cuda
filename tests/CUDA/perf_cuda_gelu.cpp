// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_gelu {

static void perf_gelu(const ncnn::Mat& a, int fast_gelu)
{
    ncnn::ParamDict pd;
    pd.set(0, fast_gelu);

    std::vector<ncnn::Mat> weights;

    perf_layer("GELU", pd, weights, a, "fast=%d", fast_gelu);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_gelu(layer_perf::make_input(ncnn::Mat(56, 56, 64)), 0);
        perf_gelu(layer_perf::make_input(ncnn::Mat(28, 28, 128)), 0);
        perf_gelu(layer_perf::make_input(ncnn::Mat(56, 56, 64)), 1);
        perf_gelu(layer_perf::make_input(ncnn::Mat(257)), 0);
        perf_gelu(layer_perf::make_input(ncnn::Mat(100000)), 0);
    });
}

} // namespace perf_cuda_gelu

int main()
{
    return perf_cuda_gelu::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
