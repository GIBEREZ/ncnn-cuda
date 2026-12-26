// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_concat {

using namespace cuda_test;

extern const char layer[] = "Concat";

static int test_cuda_concat(const ncnn::Mat& a, const ncnn::Mat& b, int axis)
{
    ncnn::ParamDict pd;
    pd.set(0, axis);
    return test_layer(layer, pd, {}, {a, b}, 1, "axis=%d", axis);
}

static int test_cuda_concat_axis()
{
    return 0
           || test_cuda_concat(RandomMat(11), RandomMat(7), 0)
           || test_cuda_concat(RandomMat(5, 7, 3), RandomMat(5, 7, 4), 0)
           || test_cuda_concat(RandomMat(5, 7, 3), RandomMat(5, 9, 3), 1)
           || test_cuda_concat(RandomMat(5, 7, 3), RandomMat(9, 7, 3), 2);
}

int run()
{
    return test_cuda_concat_axis();
}

} // namespace test_cuda_concat
#endif // NCNN_CUDA
