// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_power {

using namespace cuda_test;

extern const char layer[] = "Power";

static int test_cuda_power(const ncnn::Mat& a, float power, float scale, float shift)
{
    ncnn::ParamDict pd;
    pd.set(0, power);
    pd.set(1, scale);
    pd.set(2, shift);
    return test_layer(layer, pd, {}, a, "power=%g scale=%g shift=%g", power, scale, shift);
}

static int test_cuda_power_power_scale_shift()
{
    const ncnn::Mat a = RandomMat(129);
    const ncnn::Mat b = RandomMat(7, 5, 3);

    return 0
           || test_cuda_power(a, 2.f, 1.f, 0.f)
           || test_cuda_power(b, 2.f, 1.f, 0.f)
           || test_cuda_power(a, 0.5f, 0.25f, 1.f)
           || test_cuda_power(b, 0.5f, 0.25f, 1.f);
}

int run()
{
    return test_cuda_power_power_scale_shift();
}

} // namespace test_cuda_power
#endif // NCNN_CUDA
