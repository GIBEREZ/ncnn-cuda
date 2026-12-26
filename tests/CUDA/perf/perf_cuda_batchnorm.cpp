// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_batchnorm {

using namespace cuda_test;

extern const char layer[] = "BatchNorm";

static void perf_batchnorm(int w, int h, int c)
{
    ncnn::ParamDict pd;
    pd.set(0, c);
    const auto scale = make_input(ncnn::Mat(c), 0.25f, 1.f);
    const auto mean = make_input(ncnn::Mat(c), 0.5f, 0.f, 13);
    const auto variance = make_input(ncnn::Mat(c), 0.25f, 1.f, 31);
    const auto bias = make_input(ncnn::Mat(c), 0.125f, 0.f, 47);
    perf_layer(layer, pd, {scale, mean, variance, bias}, RandomMat(w, h, c), "channels=%d", c);
}

int run()
{
    perf_batchnorm(224, 224, 3);
    perf_batchnorm(112, 112, 32);
    perf_batchnorm(56, 56, 64);
    perf_batchnorm(28, 28, 128);
    perf_batchnorm(14, 14, 256);

    return 0;
}

} // namespace perf_cuda_batchnorm
#endif // NCNN_CUDA
