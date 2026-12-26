// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_prelu {

using namespace cuda_test;

extern const char layer[] = "PReLU";

static void perf_prelu(const ncnn::Mat& a, int num_slope)
{
    ncnn::ParamDict pd;
    pd.set(0, num_slope);

    std::vector<ncnn::Mat> weights(1);
    weights[0] = make_input(ncnn::Mat(num_slope), 0.015625f, 0.25f);

    perf_layer(layer, pd, weights, a, "slopes=%d", num_slope);
}

int run()
{
    perf_prelu(make_input(ncnn::Mat(56, 56, 64), 1.f, -0.5f), 64);
    perf_prelu(make_input(ncnn::Mat(28, 28, 128), 1.f, -0.5f), 1);
    perf_prelu(make_input(ncnn::Mat(14, 14, 256), 1.f, -0.5f), 256);
    perf_prelu(make_input(ncnn::Mat(257), 1.f, -0.5f), 1);
    perf_prelu(make_input(ncnn::Mat(100000), 1.f, -0.5f), 1);
    return 0;
}

} // namespace perf_cuda_prelu
#endif // NCNN_CUDA
