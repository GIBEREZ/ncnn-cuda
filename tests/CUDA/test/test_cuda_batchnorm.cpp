// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_batchnorm {

using namespace cuda_test;

extern const char layer[] = "BatchNorm";

static int test_cuda_batchnorm(int w, int h, int c)
{
    ncnn::ParamDict pd;
    pd.set(0, c);
    const auto scale = make_input(ncnn::Mat(c), 0.25f, 1.f);
    const auto mean = make_input(ncnn::Mat(c), 0.5f, 0.f, 13);
    const auto variance = make_input(ncnn::Mat(c), 0.25f, 1.f, 31);
    const auto bias = make_input(ncnn::Mat(c), 0.125f, 0.f, 47);
    return test_layer(layer, pd, {scale, mean, variance, bias}, RandomMat(w, h, c), "channels=%d", c);
}

static int test_cuda_batchnorm_channels()
{
    return 0
           || test_cuda_batchnorm(1, 1, 1)
           || test_cuda_batchnorm(7, 5, 3)
           || test_cuda_batchnorm(13, 17, 8)
           || test_cuda_batchnorm(3, 7, 13);
}

int run()
{
    return test_cuda_batchnorm_channels();
}

} // namespace test_cuda_batchnorm
#endif // NCNN_CUDA
