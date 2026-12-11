// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_erf {

static void perf_erf(const ncnn::Mat& a)
{
    ncnn::ParamDict pd;
    std::vector<ncnn::Mat> weights;

    perf_layer("Erf", pd, weights, a, nullptr);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_erf(layer_perf::make_input(ncnn::Mat(56, 56, 64)));
        perf_erf(layer_perf::make_input(ncnn::Mat(28, 28, 128)));
        perf_erf(layer_perf::make_input(ncnn::Mat(257)));
        perf_erf(layer_perf::make_input(ncnn::Mat(100000)));
    });
}

} // namespace perf_cuda_erf

int main()
{
    return perf_cuda_erf::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
