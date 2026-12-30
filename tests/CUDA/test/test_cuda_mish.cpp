// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_mish {

using namespace cuda_test;

extern const char layer[] = "Mish";

static int test_cuda_mish(const ncnn::Mat& a)
{
    return test_layer(layer, {}, {}, a);
}

static int test_cuda_mish_shapes()
{
    return 0
           || test_cuda_mish(RandomMat(1))
           || test_cuda_mish(RandomMat(129))
           || test_cuda_mish(RandomMat(15, 24))
           || test_cuda_mish(RandomMat(7, 5, 3))
           || test_cuda_mish(RandomMat(3, 4, 5, 7));
}

static int test_cuda_mish_parity()
{
    return 0
           || test_cuda_mish(RandomMat(124))
           || test_cuda_mish(RandomMat(127))
           || test_cuda_mish(RandomMat(128))
           || test_cuda_mish(RandomMat(17, 12))
           || test_cuda_mish(RandomMat(19, 15))
           || test_cuda_mish(RandomMat(3, 5, 13))
           || test_cuda_mish(RandomMat(5, 7, 24))
           || test_cuda_mish(RandomMat(7, 9, 12))
           || test_cuda_mish(RandomMat(3, 4, 5, 13))
           || test_cuda_mish(RandomMat(5, 6, 7, 24))
           || test_cuda_mish(RandomMat(7, 8, 9, 12))
           || test_cuda_mish(RandomMat(257))
           || test_cuda_mish(RandomMat(100000))
           || test_cuda_mish(RandomMat(56, 56, 64))
           || test_cuda_mish(RandomMat(28, 28, 128))
           || test_cuda_mish(make_input(ncnn::Mat(7, 8, 9, 12), 100.f))
           || test_cuda_mish(make_input(ncnn::Mat(7, 9, 12), 100.f))
           || test_cuda_mish(make_input(ncnn::Mat(17, 12), 100.f))
           || test_cuda_mish(make_input(ncnn::Mat(128), 100.f))
           || test_cuda_mish(make_input(ncnn::Mat(1, 1, 17), 32.f))
           || test_cuda_mish(make_input(ncnn::Mat(4, 1, 17), 32.f))
           || test_cuda_mish(make_input(ncnn::Mat(257), 32.f));
}

int run()
{
    return test_cuda_mish_shapes()
           || test_cuda_mish_parity();
}

} // namespace test_cuda_mish
#endif // NCNN_CUDA
