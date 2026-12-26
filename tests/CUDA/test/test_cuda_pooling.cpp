// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_pooling {

using namespace cuda_test;

extern const char layer[] = "Pooling";

static int test_cuda_pooling(const ncnn::Mat& a, int type, int global)
{
    ncnn::ParamDict pd;
    pd.set(0, type);
    pd.set(1, 3);
    pd.set(2, 2);
    pd.set(3, 1);
    pd.set(4, global);
    pd.set(5, 0);
    pd.set(6, 1);
    return test_layer(layer, pd, {}, a, "type=%d global=%d", type, global);
}

static int test_cuda_pooling_max()
{
    return 0
           || test_cuda_pooling(RandomMat(7, 5, 3), 0, 0)
           || test_cuda_pooling(RandomMat(9, 8, 4), 0, 1);
}

static int test_cuda_pooling_average()
{
    return 0
           || test_cuda_pooling(RandomMat(7, 5, 3), 1, 0)
           || test_cuda_pooling(RandomMat(9, 8, 4), 1, 1);
}

int run()
{
    return 0
           || test_cuda_pooling_max()
           || test_cuda_pooling_average();
}

} // namespace test_cuda_pooling
#endif // NCNN_CUDA
