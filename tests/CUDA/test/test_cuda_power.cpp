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
    int ret = test_cuda_power_power_scale_shift();
    for (float exponent : {0.f, 1.f, 2.f, 3.f, -1.f, 0.5f, 1.25f})
    {
        ret |= test_cuda_power(make_input(ncnn::Mat(7, 3, 5)), exponent, 0.5f, 1.f);
        ret |= test_cuda_power(make_input(ncnn::Mat(64, 32, 3, 7)), exponent, 0.5f, 1.f);
    }
    ret |= test_cuda_power(RandomMat(1), 0.f, 0.f, 0.f);
    ret |= test_cuda_power(RandomMat(17, 11), 3.f, -0.5f, 0.f);
    ret |= test_cuda_power(RandomMat(257, 13, 7), 2.f, -0.75f, 0.25f);
    return ret;
}

} // namespace test_cuda_power
#endif // NCNN_CUDA
