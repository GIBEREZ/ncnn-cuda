// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_copyto {

using namespace cuda_test;

extern const char layer[] = "CopyTo";

static int test_cuda_copyto(const ncnn::Mat& a, const ncnn::Mat& b, int x, int y, int z, int q, bool slice = false)
{
    ncnn::ParamDict pd;
    if (slice)
    {
        pd.set(9, IntArray(y, x));
        pd.set(11, IntArray(-2, -1));
    }
    else
    {
        pd.set(0, x);
        pd.set(1, y);
        pd.set(13, z);
        pd.set(2, q);
    }
    return test_layer(layer, pd, {}, {a, b}, 1, "x=%d y=%d z=%d q=%d slice=%d", x, y, z, q, (int)slice);
}

int run()
{
    return 0
           || test_cuda_copyto(RandomMat(31, 11), RandomMat(16, 5), 4, 2, 0, 0)
           || test_cuda_copyto(RandomMat(32, 11), RandomMat(16, 5), 16, 2, 0, 0)
           || test_cuda_copyto(RandomMat(33, 11), RandomMat(17, 5), 15, 2, 0, 0)
           || test_cuda_copyto(RandomMat(128, 17, 7), RandomMat(48, 7, 3), 32, 2, 0, 2)
           || test_cuda_copyto(RandomMat(127, 19, 3, 5), RandomMat(16, 9, 2, 4), 17, 3, 1, 1)
           || test_cuda_copyto(RandomMat(64, 31, 4, 3), RandomMat(32, 17, 2, 2), 16, 7, 1, 0)
           || test_cuda_copyto(RandomMat(17), RandomMat(3), 14, 0, 0, 0)
           || test_cuda_copyto(RandomMat(9, 13), RandomMat(9, 13), 0, 0, 0, 0)
           || test_cuda_copyto(RandomMat(9, 11), RandomMat(3, 5), -3, -233, 0, 0, true)
           || test_cuda_copyto(RandomMat(7, 5, 13), RandomMat(5, 2, 5), 1, 3, 0, 7)
           || test_cuda_copyto(RandomMat(9, 7, 5, 13), RandomMat(3, 2, 1, 7), 3, 2, 3, 2)
           || test_cuda_copyto(RandomMat(17, 11, 5, 3), RandomMat(7, 5, 2, 3), -7, -5, 0, 0, true);
}

} // namespace test_cuda_copyto
#endif // NCNN_CUDA
