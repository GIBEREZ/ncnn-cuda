// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_bnll {

using namespace cuda_test;

extern const char layer[] = "BNLL";

static int test_cuda_bnll(const ncnn::Mat& a)
{
    return test_layer(layer, {}, {}, a);
}

static int test_cuda_bnll_shapes()
{
    ncnn::Mat extremes(7);
    for (int i = 0; i < extremes.w; i++)
        extremes[i] = (i - 3) * 40.f;

    return 0
           || test_cuda_bnll(RandomMat(1))
           || test_cuda_bnll(RandomMat(129))
           || test_cuda_bnll(RandomMat(15, 24))
           || test_cuda_bnll(RandomMat(7, 5, 3))
           || test_cuda_bnll(RandomMat(3, 4, 5, 7))
           || test_cuda_bnll(extremes);
}

int run()
{
    return test_cuda_bnll_shapes();
}

} // namespace test_cuda_bnll
#endif // NCNN_CUDA
