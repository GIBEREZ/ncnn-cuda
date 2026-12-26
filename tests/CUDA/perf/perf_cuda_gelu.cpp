// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_gelu {

using namespace cuda_test;

extern const char layer[] = "GELU";

static void perf_gelu(const ncnn::Mat& a, int fast_gelu)
{
    ncnn::ParamDict pd;
    pd.set(0, fast_gelu);

    std::vector<ncnn::Mat> weights;

    perf_layer(layer, pd, weights, a, "fast=%d", fast_gelu);
}

int run()
{
    perf_gelu(make_input(ncnn::Mat(56, 56, 64)), 0);
    perf_gelu(make_input(ncnn::Mat(28, 28, 128)), 0);
    perf_gelu(make_input(ncnn::Mat(56, 56, 64)), 1);
    perf_gelu(make_input(ncnn::Mat(257)), 0);
    perf_gelu(make_input(ncnn::Mat(100000)), 0);
    return 0;
}

} // namespace perf_cuda_gelu
#endif // NCNN_CUDA
