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

static int test_cuda_sigmoid_parity()
{
    return 0
           || test_cuda_sigmoid(RandomMat(124))
           || test_cuda_sigmoid(RandomMat(127))
           || test_cuda_sigmoid(RandomMat(128))
           || test_cuda_sigmoid(RandomMat(17, 12))
           || test_cuda_sigmoid(RandomMat(19, 15))
           || test_cuda_sigmoid(RandomMat(3, 5, 13))
           || test_cuda_sigmoid(RandomMat(5, 7, 24))
           || test_cuda_sigmoid(RandomMat(7, 9, 12))
           || test_cuda_sigmoid(RandomMat(3, 4, 5, 13))
           || test_cuda_sigmoid(RandomMat(5, 6, 7, 24))
           || test_cuda_sigmoid(RandomMat(7, 8, 9, 12))
           || test_cuda_sigmoid(RandomMat(55, 57, 64))
           || test_cuda_sigmoid(RandomMat(56, 56, 64))
           || test_cuda_sigmoid(RandomMat(28, 28, 128))
           || test_cuda_sigmoid(RandomMat(14, 14, 256))
           || test_cuda_sigmoid(RandomMat(224, 224, 3))
           || test_cuda_sigmoid(RandomMat(100000))
           || test_cuda_sigmoid(make_input(ncnn::Mat(129), 96.f))
           || test_cuda_sigmoid(make_input(ncnn::Mat(9), 0.00001f))
           || test_cuda_sigmoid(make_input(ncnn::Mat(32769), 8.f))
           || test_cuda_sigmoid(make_input(ncnn::Mat(65536), 4.f));
}

int run()
{
    return test_cuda_sigmoid_shapes()
           || test_cuda_sigmoid_parity();
}

} // namespace test_cuda_sigmoid
#endif // NCNN_CUDA
