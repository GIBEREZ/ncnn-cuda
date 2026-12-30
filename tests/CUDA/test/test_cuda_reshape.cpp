// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_reshape {

using namespace cuda_test;

extern const char layer[] = "Reshape";

static int test_cuda_reshape(const ncnn::Mat& a, int w, int h, int c, int d = -233)
{
    ncnn::ParamDict pd;
    pd.set(0, w);
    pd.set(1, h);
    pd.set(2, c);
    if (d != -233)
    {
        pd.set(11, d);
        return test_layer(layer, pd, {}, a, "shape=%dx%dx%dx%d", w, h, d, c);
    }
    return test_layer(layer, pd, {}, a, "shape=%dx%dx%d", w, h, c);
}

static int test_cuda_reshape_shape()
{
    return 0
           || test_cuda_reshape(RandomMat(5, 7, 24), 40, 21, 1)
           || test_cuda_reshape(RandomMat(840), 20, 42, 1)
           || test_cuda_reshape(RandomMat(7, 3, 5), 5, -1, 3)
           || test_cuda_reshape(RandomMat(1), -1, -233, -233)
           || test_cuda_reshape(make_input(ncnn::Mat(7, 3, 5, 3), 127.f), -1, -233, -233)
           || test_cuda_reshape(RandomMat(7, 3, 5, 3), 0, -1, -233)
           || test_cuda_reshape(RandomMat(9, 5, 7), 5, 3, 3, -1)
           || test_cuda_reshape(RandomMat(7, 3, 5), 3, 7, 0)
           || test_cuda_reshape(RandomMat(16, 7, 5), 8, 7, 0, -1);
}

int run()
{
    return test_cuda_reshape_shape();
}

} // namespace test_cuda_reshape
#endif // NCNN_CUDA
