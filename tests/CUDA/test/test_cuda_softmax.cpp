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
           || test_cuda_softmax(RandomMat(7, 5, 3), -1)
           || test_cuda_softmax(RandomMat(127, 33), 0)
           || test_cuda_softmax(RandomMat(128, 33), 0)
           || test_cuda_softmax(RandomMat(129, 63), 0)
           || test_cuda_softmax(RandomMat(31, 17, 64), 0)
           || test_cuda_softmax(RandomMat(32, 65, 19), 1)
           || test_cuda_softmax(RandomMat(33, 56, 3, 4), -2)
           || test_cuda_softmax(RandomMat(5, 7, 64, 5), 1)
           || test_cuda_softmax(RandomMat(57, 55, 64), 0)
           || test_cuda_softmax(RandomMat(56, 56, 64), 2)
           || test_cuda_softmax(RandomMat(2048, 32), 1);
}

int run()
{
    int ret = test_cuda_softmax_axis();
    const ncnn::Mat a = RandomMat(7, 5, 3, 9);
    for (int axis = -4; axis < 0; axis++)
        ret |= test_cuda_softmax(a, axis);
    ret |= test_cuda_softmax(RandomMat(1, 1, 1000), 2);
    ret |= test_cuda_softmax(RandomMat(129, 3), 0);
    ret |= test_cuda_softmax(RandomMat(129, 7), 0);
    ret |= test_cuda_softmax(RandomMat(129, 15), 0);
    ret |= test_cuda_softmax(RandomMat(129, 31), 0);
    ret |= test_cuda_softmax(RandomMat(3, 129), 0);
    ret |= test_cuda_softmax(RandomMat(3, 1025), 0);
    ret |= test_cuda_softmax(RandomMat(127, 7), 1);
    ret |= test_cuda_softmax(RandomMat(255, 7), 1);
    ret |= test_cuda_softmax(RandomMat(1000), 0);
    ret |= test_cuda_softmax(RandomMat(4096), 0);
    ret |= test_cuda_softmax(RandomMat(4097), 0);
    ret |= test_cuda_softmax(make_input(ncnn::Mat(16385), 10.f, 100.f), 0);
    return ret;
}

} // namespace test_cuda_softmax
#endif // NCNN_CUDA
