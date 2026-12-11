// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_padding {

static void perf_padding(const ncnn::Mat& a, int type)
{
    ncnn::ParamDict pd;
    pd.set(0, 1);
    pd.set(1, 1);
    pd.set(2, 1);
    pd.set(3, 1);
    pd.set(4, type);
    pd.set(5, 0.f);

    std::vector<ncnn::Mat> weights;

    perf_layer("Padding", pd, weights, a, "pad=1 type=%d", type);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_padding(layer_perf::make_input(ncnn::Mat(56, 56, 64)), 0);
        perf_padding(layer_perf::make_input(ncnn::Mat(28, 28, 128)), 0);
        perf_padding(layer_perf::make_input(ncnn::Mat(56, 56, 64)), 1);
        perf_padding(layer_perf::make_input(ncnn::Mat(28, 28, 128)), 2);
    });
}

} // namespace perf_cuda_padding

int main()
{
    return perf_cuda_padding::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
