// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_flatten {

using namespace cuda_test;

extern const char layer[] = "Flatten";

static int test_cuda_flatten(const ncnn::Mat& a)
{
    return test_layer(layer, {}, {}, a);
}

static int test_cuda_flatten_shapes()
{
    return 0
           || test_cuda_flatten(RandomMat(11, 7))
           || test_cuda_flatten(RandomMat(7, 5, 3))
           || test_cuda_flatten(RandomMat(8, 4, 3, 2))
           || test_cuda_flatten(RandomMat(1))
           || test_cuda_flatten(RandomMat(255, 1, 5))
           || test_cuda_flatten(RandomMat(256, 1, 5))
           || test_cuda_flatten(RandomMat(257, 1, 5))
           || test_cuda_flatten(RandomMat(258, 1, 5))
           || test_cuda_flatten(RandomMat(260, 1, 5))
           || test_cuda_flatten(RandomMat(33, 9, 3, 5))
           || test_cuda_flatten(RandomMat(55, 55, 8));
}

int run()
{
    return test_cuda_flatten_shapes();
}

} // namespace test_cuda_flatten
#endif // NCNN_CUDA
