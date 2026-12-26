// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_absval {

using namespace cuda_test;

extern const char layer[] = "AbsVal";

static void perf_absval(const ncnn::Mat& a)
{
    ncnn::ParamDict pd;
    std::vector<ncnn::Mat> weights;

    perf_layer(layer, pd, weights, a, nullptr);
}

int run()
{
    perf_absval(make_input(ncnn::Mat(56, 56, 64), 1.f, -0.5f));
    perf_absval(make_input(ncnn::Mat(28, 28, 128), 1.f, -0.5f));
    perf_absval(make_input(ncnn::Mat(257), 1.f, -0.5f));
    perf_absval(make_input(ncnn::Mat(100000), 1.f, -0.5f));
    return 0;
}

} // namespace perf_cuda_absval
#endif // NCNN_CUDA
