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

static int test_cuda_unfold_asymmetric()
{
    ncnn::ParamDict pd;
    pd.set(1, 3);
    pd.set(11, 2);
    pd.set(2, 2);
    pd.set(12, 1);
    pd.set(3, 1);
    pd.set(13, 2);
    pd.set(4, 1);
    pd.set(15, 3);
    pd.set(14, 0);
    pd.set(16, 1);
    pd.set(18, -7.f);
    return test_layer(layer, pd, {}, make_input(ncnn::Mat(9, 5, 3), 127.f),
                      "kernel=3x2 dilation=2x1 stride=1x2 padding=1,3,0,1 value=-7");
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
           || test_cuda_unfold_padding()
           || test_cuda_unfold(RandomMat(1, 1, 1), 3, 1, 1, 1)
           || test_cuda_unfold_asymmetric()
           || test_cuda_unfold(RandomMat(9, 7, 3), 5, 1, 2, 2)
           || test_cuda_unfold(RandomMat(13, 11, 3), 5, 2, 1, -234)
           || test_cuda_unfold(RandomMat(31, 1, 3), 1, 1, 1, 0)
           || test_cuda_unfold(RandomMat(32, 1, 3), 1, 1, 1, 0)
           || test_cuda_unfold(RandomMat(7, 5, 3), 1, 1, 1, 0)
           || test_cuda_unfold(RandomMat(7, 5, 3), 1, 1, 2, 0);
}

} // namespace test_cuda_unfold
#endif // NCNN_CUDA
