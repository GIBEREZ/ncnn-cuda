// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_prelu {

using namespace cuda_test;

extern const char layer[] = "PReLU";

static int test_cuda_prelu(const ncnn::Mat& a, int slopes)
{
    ncnn::ParamDict pd;
    pd.set(0, slopes);
    return test_layer(layer, pd, {make_input(ncnn::Mat(slopes), 0.125f, 0.25f)}, a, "slopes=%d", slopes);
}

static int test_cuda_prelu_shared()
{
    return 0
           || test_cuda_prelu(RandomMat(17), 1)
           || test_cuda_prelu(RandomMat(7, 3, 5), 1)
           || test_cuda_prelu(RandomMat(1), 1)
           || test_cuda_prelu(RandomMat(128, 33), 1)
           || test_cuda_prelu(RandomMat(17, 5, 3, 9), 1);
}

static int test_cuda_prelu_per_channel()
{
    return 0
           || test_cuda_prelu(RandomMat(7, 3, 5), 5)
           || test_cuda_prelu(RandomMat(5, 3, 2, 4), 4)
           || test_cuda_prelu(RandomMat(63), 63)
           || test_cuda_prelu(RandomMat(64), 64)
           || test_cuda_prelu(RandomMat(65, 19), 19)
           || test_cuda_prelu(RandomMat(128, 19), 19)
           || test_cuda_prelu(RandomMat(14, 14, 64), 64)
           || test_cuda_prelu(RandomMat(31, 33, 63), 63)
           || test_cuda_prelu(RandomMat(256, 4, 3, 9), 9);
}

int run()
{
    ncnn::ParamDict pd;
    pd.set(0, 3);
    ncnn::Mat slopes(3);
    slopes[0] = -0.5f;
    slopes[1] = 0.f;
    slopes[2] = 1.5f;
    return 0
           || test_cuda_prelu_shared()
           || test_cuda_prelu_per_channel()
           || test_layer(layer, pd, {slopes}, make_input(ncnn::Mat(33, 5, 3)), "signed slopes");
}

} // namespace test_cuda_prelu
#endif // NCNN_CUDA
