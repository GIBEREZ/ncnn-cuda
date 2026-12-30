// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_unfold {

using namespace cuda_test;

extern const char layer[] = "Unfold";

static void perf_unfold(const ncnn::Mat& a, int kernel, int dilation, int stride, int padding)
{
    ncnn::ParamDict pd;
    pd.set(1, kernel);
    pd.set(2, dilation);
    pd.set(3, stride);
    pd.set(4, padding);
    perf_layer(layer, pd, {}, a, "kernel=%d dilation=%d stride=%d padding=%d",
                      kernel, dilation, stride, padding);
}

int run()
{
    perf_unfold(RandomMat(55, 57, 32), 3, 1, 1, 1);
    perf_unfold(RandomMat(112, 112, 16), 3, 1, 2, -233);
    perf_unfold(RandomMat(56, 56, 64), 1, 1, 1, 0);
    perf_unfold(RandomMat(55, 57, 64), 1, 1, 1, 0);
    perf_unfold(RandomMat(55, 57, 32), 5, 1, 2, 2);

    return 0;
}

} // namespace perf_cuda_unfold
#endif // NCNN_CUDA
