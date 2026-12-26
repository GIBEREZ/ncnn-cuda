// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_cumulativesum {

using namespace cuda_test;

extern const char layer[] = "CumulativeSum";

static int test_cuda_cumulativesum(const ncnn::Mat& a, int axis)
{
    ncnn::ParamDict pd;
    pd.set(0, axis);
    return test_layer(layer, pd, {}, a, "axis=%d", axis);
}

static int test_cuda_cumulativesum_axis()
{
    const ncnn::Mat a = RandomMat(3, 2, 5, 7);
    return 0
           || test_cuda_cumulativesum(RandomMat(129), 0)
           || test_cuda_cumulativesum(RandomMat(13, 17), 1)
           || test_cuda_cumulativesum(a, 0)
           || test_cuda_cumulativesum(a, 1)
           || test_cuda_cumulativesum(a, 2)
           || test_cuda_cumulativesum(a, 3);
}

int run()
{
    return test_cuda_cumulativesum_axis();
}

} // namespace test_cuda_cumulativesum
#endif // NCNN_CUDA
