// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_glu {

using namespace cuda_test;

extern const char layer[] = "GLU";

static int test_cuda_glu(const ncnn::Mat& a, int axis)
{
    ncnn::ParamDict pd;
    pd.set(0, axis);
    return test_layer(layer, pd, {}, a, "axis=%d", axis);
}

static int test_cuda_glu_axis()
{
    return 0
           || test_cuda_glu(RandomMat(14), 0)
           || test_cuda_glu(RandomMat(8, 5), 1)
           || test_cuda_glu(RandomMat(7, 5, 6), 0)
           || test_cuda_glu(RandomMat(8, 5, 3), -1);
}

static int test_cuda_glu_all_axes(const ncnn::Mat& input)
{
    for (int axis = 0; axis < input.dims; ++axis)
    {
        if (test_cuda_glu(input, axis) || test_cuda_glu(input, axis - input.dims))
            return 1;
    }
    return 0;
}

int run()
{
    // Odd split lengths drop the trailing value. Input and output channel padding can differ.
    return test_cuda_glu_axis()
           || test_cuda_glu(RandomMat(2), -1)
           || test_cuda_glu(RandomMat(7), 0)
           || test_cuda_glu(RandomMat(48), 0)
           || test_cuda_glu_all_axes(RandomMat(3, 5))
           || test_cuda_glu_all_axes(RandomMat(16, 8))
           || test_cuda_glu_all_axes(RandomMat(7, 9, 5))
           || test_cuda_glu_all_axes(RandomMat(8, 6, 4))
           || test_cuda_glu_all_axes(RandomMat(5, 7, 3, 9))
           || test_cuda_glu_all_axes(RandomMat(16, 4, 6, 8))
           || test_cuda_glu(RandomMat(2050, 3, 8), -1)
           || test_cuda_glu(RandomMat(4096, 128), 1)
           || test_cuda_glu(RandomMat(55, 57, 128), 0);
}

} // namespace test_cuda_glu
#endif // NCNN_CUDA
