// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_sigmoid {

using namespace cuda_test;

extern const char layer[] = "Sigmoid";

static int test_cuda_sigmoid(const ncnn::Mat& a)
{
    return test_layer(layer, {}, {}, a);
}

static int test_cuda_sigmoid_shapes()
{
    return 0
           || test_cuda_sigmoid(RandomMat(1))
           || test_cuda_sigmoid(RandomMat(129))
           || test_cuda_sigmoid(RandomMat(15, 24))
           || test_cuda_sigmoid(RandomMat(7, 5, 3))
           || test_cuda_sigmoid(RandomMat(3, 4, 5, 7));
}

int run()
{
    return test_cuda_sigmoid_shapes();
}

} // namespace test_cuda_sigmoid
#endif // NCNN_CUDA
