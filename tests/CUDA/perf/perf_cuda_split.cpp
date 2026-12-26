// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_split {

using namespace cuda_test;

extern const char layer[] = "Split";

static void perf_split(const ncnn::Mat& a, int outputs)
{
    ncnn::ParamDict pd;
    std::vector<ncnn::Mat> weights;

    perf_layer(layer, pd, weights, std::vector<ncnn::Mat>{a}, outputs, "outputs=%d", outputs);
}

int run()
{
    perf_split(make_input(ncnn::Mat(56, 56, 64)), 2);
    perf_split(make_input(ncnn::Mat(28, 28, 128)), 3);
    perf_split(make_input(ncnn::Mat(100000)), 2);
    return 0;
}

} // namespace perf_cuda_split
#endif // NCNN_CUDA
