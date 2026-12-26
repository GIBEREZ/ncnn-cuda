// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_bias {

using namespace cuda_test;

extern const char layer[] = "Bias";

static void perf_bias(const ncnn::Mat& a)
{
    ncnn::ParamDict pd;
    pd.set(0, a.c);

    std::vector<ncnn::Mat> weights(1);
    weights[0] = make_input(ncnn::Mat(a.c), 0.015625f, 0.125f);

    perf_layer(layer, pd, weights, a, nullptr);
}

int run()
{
    perf_bias(make_input(ncnn::Mat(56, 56, 64)));
    perf_bias(make_input(ncnn::Mat(28, 28, 128)));
    perf_bias(make_input(ncnn::Mat(14, 14, 256)));
    perf_bias(make_input(ncnn::Mat(257)));
    perf_bias(make_input(ncnn::Mat(100000)));
    return 0;
}

} // namespace perf_cuda_bias
#endif // NCNN_CUDA
