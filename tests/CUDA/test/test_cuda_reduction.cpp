// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_reduction {

using namespace cuda_test;

extern const char layer[] = "Reduction";

static int test_cuda_reduction(const ncnn::Mat& a, int op, int keepdims)
{
    ncnn::ParamDict pd;
    pd.set(0, op);
    pd.set(1, 1);
    pd.set(2, 1.f);
    pd.set(4, keepdims);
    return test_layer(layer, pd, {}, a, "op=%d keepdims=%d", op, keepdims);
}

static int test_cuda_reduction_axes(const ncnn::Mat& a, int op, const ncnn::Mat& axes, int keepdims)
{
    ncnn::ParamDict pd;
    pd.set(0, op);
    pd.set(1, 0);
    pd.set(2, 0.75f);
    pd.set(3, axes);
    pd.set(4, keepdims);
    pd.set(5, 1);
    const int* axis = axes;
    return test_layer(layer, pd, {}, a, "op=%d count=%d axes=%d,%d,%d keepdims=%d", op, axes.w, axis[0],
                      axes.w > 1 ? axis[1] : -1, axes.w > 2 ? axis[2] : -1, keepdims);
}

static int test_cuda_reduction_operation()
{
    return 0
           || test_cuda_reduction(RandomMat(127), 0, 0)
           || test_cuda_reduction(RandomMat(7, 5, 3), 3, 0)
           || test_cuda_reduction(RandomMat(7, 5, 3), 4, 1)
           || test_cuda_reduction(RandomMat(7, 5, 3), 5, 1)
           || test_cuda_reduction_axes(RandomMat(31, 63), 0, IntArray(0), 1)
           || test_cuda_reduction_axes(RandomMat(32, 64), 0, IntArray(0), 0)
           || test_cuda_reduction_axes(RandomMat(33, 65), 10, IntArray(0), 0)
           || test_cuda_reduction_axes(RandomMat(127, 1023), 0, IntArray(0), 1)
           || test_cuda_reduction_axes(RandomMat(128, 1024), 10, IntArray(0), 0)
           || test_cuda_reduction_axes(RandomMat(129, 1025), 0, IntArray(0), 0)
           || test_cuda_reduction_axes(RandomMat(1024, 127), 10, IntArray(1), 0)
           || test_cuda_reduction_axes(RandomMat(19, 17, 64), 4, IntArray(0), 1)
           || test_cuda_reduction_axes(RandomMat(15, 17, 9, 65), 8, IntArray(0), 0)
           || test_cuda_reduction_axes(RandomMat(16, 16, 7, 11), 2, IntArray(0, 2, 3), 1)
           || test_cuda_reduction_axes(RandomMat(33, 7, 8, 9), 0, IntArray(0, 1, 2), 0);
}

int run()
{
    int ret = test_cuda_reduction_operation();
    for (int op = 0; op <= 10; op++)
    {
        // Keep products near one and the input to LogSum positive.
        const ncnn::Mat a = op == 6 || op == 9 ? make_input(ncnn::Mat(7, 5, 3), 0.125f, 1.f) : RandomMat(7, 5, 3);
        ret |= test_cuda_reduction(a, op, op % 2);
        ret |= test_cuda_reduction_axes(a, op, IntArray(-1), 0);
        ret |= test_cuda_reduction_axes(a, op, IntArray(0, 2), 1);
    }

    const ncnn::Mat b = RandomMat(5, 3, 7, 9);
    ret |= test_cuda_reduction_axes(b, 3, IntArray(1), 0);
    ret |= test_cuda_reduction_axes(b, 3, IntArray(2), 1);
    ret |= test_cuda_reduction_axes(b, 3, IntArray(1, 3), 0);
    ret |= test_cuda_reduction_axes(b, 3, IntArray(0, 2), 1);
    ret |= test_cuda_reduction_axes(b, 3, IntArray(0, 3), 0);
    ret |= test_cuda_reduction_axes(b, 3, IntArray(1, 2), 1);
    ret |= test_cuda_reduction_axes(b, 3, IntArray(2, 3), 0);
    ret |= test_cuda_reduction_axes(b, 3, IntArray(0, 1), 1);
    ret |= test_cuda_reduction_axes(b, 3, IntArray(0, 1, 3), 0);
    ret |= test_cuda_reduction_axes(b, 3, IntArray(1, 2, 3), 1);
    ret |= test_cuda_reduction(RandomMat(65535), 4, 0);
    ret |= test_cuda_reduction(RandomMat(65536), 3, 1);
    ret |= test_cuda_reduction(RandomMat(55, 57, 64), 0, 0);
    ret |= test_cuda_reduction_axes(make_input(ncnn::Mat(127, 3), 1.f, 100.f), 10, IntArray(1), 1);
    return ret;
}

} // namespace test_cuda_reduction
#endif // NCNN_CUDA
