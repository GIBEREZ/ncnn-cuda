// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_reshape {

using namespace cuda_test;

extern const char layer[] = "Reshape";

static int test_cuda_reshape(const ncnn::Mat& a, int w, int h, int c)
{
    ncnn::ParamDict pd;
    pd.set(0, w);
    pd.set(1, h);
    pd.set(2, c);
    return test_layer(layer, pd, {}, a, "shape=%dx%dx%d", w, h, c);
}

static int test_cuda_reshape_shape()
{
    return 0
           || test_cuda_reshape(RandomMat(5, 7, 24), 40, 21, 1)
           || test_cuda_reshape(RandomMat(840), 20, 42, 1)
           || test_cuda_reshape(RandomMat(7, 3, 5), 5, -1, 3);
}

int run()
{
    return test_cuda_reshape_shape();
}

} // namespace test_cuda_reshape
#endif // NCNN_CUDA
