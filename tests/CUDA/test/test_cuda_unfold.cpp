// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_unfold {

using namespace cuda_test;

extern const char layer[] = "Unfold";

static int test_cuda_unfold(const ncnn::Mat& a, int kernel, int dilation, int stride, int padding)
{
    ncnn::ParamDict pd;
    pd.set(1, kernel);
    pd.set(2, dilation);
    pd.set(3, stride);
    pd.set(4, padding);
    return test_layer(layer, pd, {}, a, "kernel=%d dilation=%d stride=%d padding=%d",
                      kernel, dilation, stride, padding);
}

static int test_cuda_unfold_kernel()
{
    return 0
           || test_cuda_unfold(RandomMat(5, 3, 2), 1, 1, 1, 0)
           || test_cuda_unfold(RandomMat(7, 5, 3), 3, 1, 2, 1)
           || test_cuda_unfold(RandomMat(11, 9, 5), 3, 2, 1, 0);
}

static int test_cuda_unfold_padding()
{
    return 0
           || test_cuda_unfold(RandomMat(8, 9, 7), 3, 1, 2, -233)
           || test_cuda_unfold(RandomMat(8, 9, 7), 3, 1, 2, -234);
}

int run()
{
    return 0
           || test_cuda_unfold_kernel()
           || test_cuda_unfold_padding();
}

} // namespace test_cuda_unfold
#endif // NCNN_CUDA
