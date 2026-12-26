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
    return 0
           || test_cuda_bnll(RandomMat(1))
           || test_cuda_bnll(RandomMat(129))
           || test_cuda_bnll(RandomMat(15, 24))
           || test_cuda_bnll(RandomMat(7, 5, 3))
           || test_cuda_bnll(RandomMat(3, 4, 5, 7));
}

int run()
{
    return test_cuda_bnll_shapes();
}

} // namespace test_cuda_bnll
#endif // NCNN_CUDA
