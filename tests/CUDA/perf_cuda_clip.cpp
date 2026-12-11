// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_clip {

static void perf_clip(const ncnn::Mat& a, float min_value, float max_value)
{
    ncnn::ParamDict pd;
    pd.set(0, min_value);
    pd.set(1, max_value);

    std::vector<ncnn::Mat> weights;

    perf_layer("Clip", pd, weights, a, "min=%.2f max=%.2f", min_value, max_value);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_clip(layer_perf::make_input(ncnn::Mat(56, 56, 64), 4.f, -0.5f), -0.25f, 0.25f);
        perf_clip(layer_perf::make_input(ncnn::Mat(28, 28, 128), 4.f, 0.5f), -0.25f, 0.25f);
        perf_clip(layer_perf::make_input(ncnn::Mat(14, 14, 256), 4.f), -0.5f, 0.75f);
        perf_clip(layer_perf::make_input(ncnn::Mat(257), 4.f, -0.5f), -0.25f, 0.25f);
        perf_clip(layer_perf::make_input(ncnn::Mat(100000), 4.f, -0.5f), -0.25f, 0.25f);
    });
}

} // namespace perf_cuda_clip

int main()
{
    return perf_cuda_clip::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
