// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_crop {

using namespace cuda_test;

extern const char layer[] = "Crop";

static int test_cuda_crop(const ncnn::Mat& a, int offset)
{
    ncnn::ParamDict pd;
    pd.set(0, offset);
    pd.set(1, offset);
    pd.set(2, 1);
    pd.set(3, 7);
    pd.set(4, 3);
    pd.set(5, 2);
    return test_layer(layer, pd, {}, a, "offset=%d", offset);
}

static int test_cuda_crop_axis(const ncnn::Mat& a, int axis, int start, int end)
{
    ncnn::ParamDict pd;
    pd.set(9, IntArray(start));
    pd.set(10, IntArray(end));
    pd.set(11, IntArray(axis));
    return test_layer(layer, pd, {}, a, "axis=%d start=%d end=%d", axis, start, end);
}

static int test_cuda_crop_offset()
{
    return 0
           || test_cuda_crop(RandomMat(9, 7, 5), 0)
           || test_cuda_crop(RandomMat(9, 7, 5), 2);
}

static int test_cuda_crop_slice()
{
    return 0
           || test_cuda_crop_axis(RandomMat(9, 7, 5), 2, 1, 6)
           || test_cuda_crop_axis(RandomMat(9, 7, 5), 0, 0, 3);
}

int run()
{
    return 0
           || test_cuda_crop_offset()
           || test_cuda_crop_slice();
}

} // namespace test_cuda_crop
#endif // NCNN_CUDA
