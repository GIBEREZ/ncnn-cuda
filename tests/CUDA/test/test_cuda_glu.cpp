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

int run()
{
    return test_cuda_glu_axis();
}

} // namespace test_cuda_glu
#endif // NCNN_CUDA
