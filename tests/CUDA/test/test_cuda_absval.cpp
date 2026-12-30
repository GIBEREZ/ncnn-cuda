// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_absval {

using namespace cuda_test;

extern const char layer[] = "AbsVal";

static int test_cuda_absval(const ncnn::Mat& a)
{
    return test_layer(layer, {}, {}, a);
}

static int test_cuda_absval_shapes()
{
    return 0
           || test_cuda_absval(RandomMat(1))
           || test_cuda_absval(RandomMat(129))
           || test_cuda_absval(RandomMat(15, 24))
           || test_cuda_absval(RandomMat(7, 5, 3))
           || test_cuda_absval(RandomMat(3, 4, 5, 7));
}

int run()
{
    return test_cuda_absval_shapes()
           || test_cuda_absval(make_input(ncnn::Mat(1025), 4.f))
           || test_cuda_absval(make_input(ncnn::Mat(17, 3, 5), 0.f));
}

} // namespace test_cuda_absval
#endif // NCNN_CUDA
