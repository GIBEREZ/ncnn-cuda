// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_padding {

using namespace cuda_test;

extern const char layer[] = "Padding";

static void perf_padding(const ncnn::Mat& a, int type)
{
    ncnn::ParamDict pd;
    pd.set(0, 1);
    pd.set(1, 1);
    pd.set(2, 1);
    pd.set(3, 1);
    pd.set(4, type);
    pd.set(5, 0.f);

    std::vector<ncnn::Mat> weights;

    perf_layer(layer, pd, weights, a, "pad=1 type=%d", type);
}

int run()
{
    perf_padding(make_input(ncnn::Mat(56, 56, 64)), 0);
    perf_padding(make_input(ncnn::Mat(28, 28, 128)), 0);
    perf_padding(make_input(ncnn::Mat(56, 56, 64)), 1);
    perf_padding(make_input(ncnn::Mat(28, 28, 128)), 2);
    return 0;
}

} // namespace perf_cuda_padding
#endif // NCNN_CUDA
