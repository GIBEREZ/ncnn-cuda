// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_expanddims {

using namespace cuda_test;

extern const char layer[] = "ExpandDims";

static int test_cuda_expanddims(const ncnn::Mat& a, const ncnn::Mat& axes)
{
    ncnn::ParamDict pd;
    pd.set(3, axes);
    return test_layer(layer, pd, {}, a, "axes=%d first=%d", axes.w, ((const int*)axes)[0]);
}

int run()
{
    return 0
           || test_cuda_expanddims(RandomMat(63, 5), IntArray(1))
           || test_cuda_expanddims(RandomMat(65, 7), IntArray(-2))
           || test_cuda_expanddims(RandomMat(513, 9), IntArray(1))
           || test_cuda_expanddims(RandomMat(9, 13, 7), IntArray(0))
           || test_cuda_expanddims(RandomMat(1), IntArray(0))
           || test_cuda_expanddims(RandomMat(17), IntArray(-1))
           || test_cuda_expanddims(RandomMat(9), IntArray(1, 2))
           || test_cuda_expanddims(RandomMat(7), IntArray(0, 2, 3))
           || test_cuda_expanddims(RandomMat(7, 5), IntArray(-2))
           || test_cuda_expanddims(RandomMat(7, 9), IntArray(0, 2))
           || test_cuda_expanddims(RandomMat(3, 5, 7), IntArray(0))
           || test_cuda_expanddims(RandomMat(5, 7, 11), IntArray(1))
           || test_cuda_expanddims(RandomMat(5, 7, 11), IntArray(-1));
}

} // namespace test_cuda_expanddims
#endif // NCNN_CUDA
