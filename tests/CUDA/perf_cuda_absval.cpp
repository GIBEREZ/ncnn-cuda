// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_absval {

static void perf_absval(const ncnn::Mat& a)
{
    ncnn::ParamDict pd;
    std::vector<ncnn::Mat> weights;

    perf_layer("AbsVal", pd, weights, a, nullptr);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_absval(layer_perf::make_input(ncnn::Mat(56, 56, 64), 1.f, -0.5f));
        perf_absval(layer_perf::make_input(ncnn::Mat(28, 28, 128), 1.f, -0.5f));
        perf_absval(layer_perf::make_input(ncnn::Mat(257), 1.f, -0.5f));
        perf_absval(layer_perf::make_input(ncnn::Mat(100000), 1.f, -0.5f));
    });
}

} // namespace perf_cuda_absval

int main()
{
    return perf_cuda_absval::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
