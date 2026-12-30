// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_squeeze {

using namespace cuda_test;

extern const char layer[] = "Squeeze";

static int test_cuda_squeeze(const ncnn::Mat& a, const ncnn::Mat& axes, int flags = 0)
{
    ncnn::ParamDict pd;
    pd.set(0, flags & 1);
    pd.set(1, (flags >> 1) & 1);
    pd.set(11, (flags >> 2) & 1);
    pd.set(2, (flags >> 3) & 1);
    if (!axes.empty()) pd.set(3, axes);
    return test_layer(layer, pd, {}, a, "flags=%d axes=%d first=%d", flags, axes.w, axes.empty() ? 0 : ((const int*)axes)[0]);
}

int run()
{
    return 0
           || test_cuda_squeeze(RandomMat(63, 1, 5), IntArray(1))
           || test_cuda_squeeze(RandomMat(65, 1, 7), IntArray(-2))
           || test_cuda_squeeze(RandomMat(513, 1, 9), IntArray(1))
           || test_cuda_squeeze(RandomMat(9, 13, 7, 1), IntArray(0))
           || test_cuda_squeeze(RandomMat(1), IntArray(0))
           || test_cuda_squeeze(RandomMat(1, 7), IntArray(-1))
           || test_cuda_squeeze(RandomMat(1, 1), IntArray(0, 1))
           || test_cuda_squeeze(RandomMat(5, 1, 7), IntArray(-2))
           || test_cuda_squeeze(RandomMat(1, 3, 1, 7), IntArray(0, -1, 1))
           || test_cuda_squeeze(RandomMat(3, 5, 7, 1), IntArray(0))
           || test_cuda_squeeze(RandomMat(1, 1, 1, 1), {}, 15)
           || test_cuda_squeeze(RandomMat(7, 1, 1, 13), {}, 6)
           || test_cuda_squeeze(RandomMat(3, 5, 7), IntArray(0, -1));
}

} // namespace test_cuda_squeeze
#endif // NCNN_CUDA
