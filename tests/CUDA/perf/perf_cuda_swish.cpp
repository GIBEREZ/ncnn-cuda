// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_swish {

using namespace cuda_test;

extern const char layer[] = "Swish";

static void perf_swish(const ncnn::Mat& a)
{
    ncnn::ParamDict pd;
    std::vector<ncnn::Mat> weights;

    perf_layer(layer, pd, weights, a, nullptr);
}

int run()
{
    perf_swish(make_input(ncnn::Mat(56, 56, 64)));
    perf_swish(make_input(ncnn::Mat(28, 28, 128)));
    perf_swish(make_input(ncnn::Mat(257)));
    perf_swish(make_input(ncnn::Mat(100000)));
    return 0;
}

} // namespace perf_cuda_swish
#endif // NCNN_CUDA
