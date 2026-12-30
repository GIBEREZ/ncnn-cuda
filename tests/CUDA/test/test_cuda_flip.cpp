// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_flip {

using namespace cuda_test;

extern const char layer[] = "Flip";

static int test_cuda_flip(const ncnn::Mat& a, const ncnn::Mat& axes)
{
    ncnn::ParamDict pd;
    if (!axes.empty()) pd.set(0, axes);
    int mask = 0;
    for (int i = 0; i < axes.w; ++i)
    {
        const int axis = ((const int*)axes)[i];
        mask |= 1 << (axis < 0 ? a.dims + axis : axis);
    }
    return test_layer(layer, pd, {}, a, "axis_mask=%d", mask);
}

int run()
{
    return 0
           || test_cuda_flip(RandomMat(31, 9), IntArray(0, -1))
           || test_cuda_flip(RandomMat(32, 5, 3), IntArray(-1))
           || test_cuda_flip(RandomMat(33, 5, 3), IntArray(0, 1))
           || test_cuda_flip(RandomMat(127, 13, 7), IntArray(0, -1))
           || test_cuda_flip(RandomMat(128, 11, 5, 7), IntArray(0, 1, 2, 3))
           || test_cuda_flip(RandomMat(64, 9, 5, 11), IntArray(1, 2))
           || test_cuda_flip(RandomMat(1), IntArray(0))
           || test_cuda_flip(RandomMat(129), IntArray(-1))
           || test_cuda_flip(RandomMat(5, 9), IntArray(0, 1))
           || test_cuda_flip(RandomMat(5, 7, 13), {})
           || test_cuda_flip(RandomMat(7, 5, 13), IntArray(0, -1))
           || test_cuda_flip(RandomMat(4, 3, 7, 5), IntArray(0, 1, 2, 3))
           || test_cuda_flip(RandomMat(11, 3, 5, 7), IntArray(-2, 1, 1));
}

} // namespace test_cuda_flip
#endif // NCNN_CUDA
