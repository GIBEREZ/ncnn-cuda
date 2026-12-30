// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_softplus {

using namespace cuda_test;

extern const char layer[] = "Softplus";

static int test_cuda_softplus(const ncnn::Mat& a)
{
    return test_layer(layer, {}, {}, a);
}

static int test_cuda_softplus_shapes()
{
    return 0
           || test_cuda_softplus(RandomMat(1))
           || test_cuda_softplus(RandomMat(129))
           || test_cuda_softplus(RandomMat(15, 24))
           || test_cuda_softplus(RandomMat(7, 5, 3))
           || test_cuda_softplus(RandomMat(3, 4, 5, 7));
}

static int test_cuda_softplus_parity()
{
    return 0
           || test_cuda_softplus(RandomMat(124))
           || test_cuda_softplus(RandomMat(127))
           || test_cuda_softplus(RandomMat(128))
           || test_cuda_softplus(RandomMat(17, 12))
           || test_cuda_softplus(RandomMat(19, 15))
           || test_cuda_softplus(RandomMat(3, 5, 13))
           || test_cuda_softplus(RandomMat(5, 7, 24))
           || test_cuda_softplus(RandomMat(7, 9, 12))
           || test_cuda_softplus(RandomMat(3, 4, 5, 13))
           || test_cuda_softplus(RandomMat(5, 6, 7, 24))
           || test_cuda_softplus(RandomMat(7, 8, 9, 12))
           || test_cuda_softplus(RandomMat(57, 55, 64))
           || test_cuda_softplus(RandomMat(257, 1024))
           || test_cuda_softplus(make_input(ncnn::Mat(7), 0.0001f))
           || test_cuda_softplus(make_input(ncnn::Mat(128), 24.f))
           || test_cuda_softplus(make_input(ncnn::Mat(257), 80.f));
}

int run()
{
    return test_cuda_softplus_shapes()
           || test_cuda_softplus_parity();
}

} // namespace test_cuda_softplus
#endif // NCNN_CUDA
