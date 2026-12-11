// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_cumulativesum {

static void perf_cumulativesum(const ncnn::Mat& a, int axis)
{
    ncnn::ParamDict pd;
    pd.set(0, axis);

    std::vector<ncnn::Mat> weights;

    perf_layer("CumulativeSum", pd, weights, a, "axis=%d", axis);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_cumulativesum(layer_perf::make_input(ncnn::Mat(3, 2, 5, 7)), 0);
        const ncnn::Mat a4 = layer_perf::make_input(ncnn::Mat(32, 24, 8, 16));
        perf_cumulativesum(a4, 0);
        perf_cumulativesum(a4, 1);
        perf_cumulativesum(a4, 2);
        perf_cumulativesum(a4, 3);
        perf_cumulativesum(layer_perf::make_input(ncnn::Mat(256, 128)), 1);
        perf_cumulativesum(layer_perf::make_input(ncnn::Mat(100000)), 0);
    });
}

} // namespace perf_cuda_cumulativesum

int main()
{
    return perf_cuda_cumulativesum::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
