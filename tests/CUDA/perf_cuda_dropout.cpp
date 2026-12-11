// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_dropout {

static void perf_dropout(const ncnn::Mat& a, float scale)
{
    ncnn::ParamDict pd;
    pd.set(0, scale);

    std::vector<ncnn::Mat> weights;

    perf_layer("Dropout", pd, weights, a, "scale=%.2f", scale);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_dropout(layer_perf::make_input(ncnn::Mat(56, 56, 64)), 1.f);
        perf_dropout(layer_perf::make_input(ncnn::Mat(14, 14, 256)), 1.f);
        perf_dropout(layer_perf::make_input(ncnn::Mat(56, 56, 64)), 0.5f);
        perf_dropout(layer_perf::make_input(ncnn::Mat(257)), 1.f);
        perf_dropout(layer_perf::make_input(ncnn::Mat(100000)), 1.f);
    });
}

} // namespace perf_cuda_dropout

int main()
{
    return perf_cuda_dropout::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
