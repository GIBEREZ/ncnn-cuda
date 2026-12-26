// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_permute {

using namespace cuda_test;

extern const char layer[] = "Permute";

static int test_cuda_permute(const ncnn::Mat& a, int order)
{
    ncnn::ParamDict pd;
    pd.set(0, order);
    return test_layer(layer, pd, {}, a, "order=%d", order);
}

static int test_cuda_permute_order()
{
    return 0
           || test_cuda_permute(RandomMat(7, 5), 1)
           || test_cuda_permute(RandomMat(7, 5, 3), 0)
           || test_cuda_permute(RandomMat(7, 5, 3), 1)
           || test_cuda_permute(RandomMat(7, 5, 3), 2)
           || test_cuda_permute(RandomMat(7, 5, 3), 3)
           || test_cuda_permute(RandomMat(7, 5, 3), 4)
           || test_cuda_permute(RandomMat(7, 5, 3), 5)
           || test_cuda_permute(RandomMat(7, 5, 3, 2), 23);
}

int run()
{
    return test_cuda_permute_order();
}

} // namespace test_cuda_permute
#endif // NCNN_CUDA
