// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_mish {

using namespace cuda_test;

extern const char layer[] = "Mish";

static void perf_mish(const ncnn::Mat& a)
{
    ncnn::ParamDict pd;
    std::vector<ncnn::Mat> weights;

    perf_layer(layer, pd, weights, a, nullptr);
}

int run()
{
    perf_mish(make_input(ncnn::Mat(56, 56, 64)));
    perf_mish(make_input(ncnn::Mat(28, 28, 128)));
    perf_mish(make_input(ncnn::Mat(257)));
    perf_mish(make_input(ncnn::Mat(100000)));
    return 0;
}

} // namespace perf_cuda_mish
#endif // NCNN_CUDA
