// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_softmax {

using namespace cuda_test;

extern const char layer[] = "Softmax";

static int test_cuda_softmax(const ncnn::Mat& a, int axis)
{
    ncnn::ParamDict pd;
    pd.set(0, axis);
    pd.set(1, 1);
    return test_layer(layer, pd, {}, a, "axis=%d", axis);
}

static int test_cuda_softmax_axis()
{
    return 0
           || test_cuda_softmax(RandomMat(1), 0)
           || test_cuda_softmax(RandomMat(129), 0)
           || test_cuda_softmax(RandomMat(13, 7), 1)
           || test_cuda_softmax(RandomMat(7, 5, 3), 0)
           || test_cuda_softmax(RandomMat(7, 5, 3), 1)
           || test_cuda_softmax(RandomMat(7, 5, 3), 2)
           || test_cuda_softmax(RandomMat(7, 5, 3), -1);
}

int run()
{
    return test_cuda_softmax_axis();
}

} // namespace test_cuda_softmax
#endif // NCNN_CUDA
