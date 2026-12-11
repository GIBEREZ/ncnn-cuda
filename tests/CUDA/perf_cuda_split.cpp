// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_split {

static void perf_split(const ncnn::Mat& a, int outputs)
{
    ncnn::ParamDict pd;
    std::vector<ncnn::Mat> weights;

    perf_layer("Split", pd, weights, std::vector<ncnn::Mat>{a}, outputs, "outputs=%d", outputs);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_split(layer_perf::make_input(ncnn::Mat(56, 56, 64)), 2);
        perf_split(layer_perf::make_input(ncnn::Mat(28, 28, 128)), 3);
        perf_split(layer_perf::make_input(ncnn::Mat(100000)), 2);
    });
}

} // namespace perf_cuda_split

int main()
{
    return perf_cuda_split::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
