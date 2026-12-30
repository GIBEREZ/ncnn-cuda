// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_exp {

using namespace cuda_test;

extern const char layer[] = "Exp";

static int test_cuda_exp(const ncnn::Mat& a, float base, float scale, float shift)
{
    ncnn::ParamDict pd;
    pd.set(0, base);
    pd.set(1, scale);
    pd.set(2, shift);
    return test_layer(layer, pd, {}, a, "base=%g scale=%g shift=%g", base, scale, shift);
}

static int test_cuda_exp_base_scale_shift()
{
    const ncnn::Mat a = RandomMat(129);
    const ncnn::Mat b = RandomMat(7, 5, 3);

    ncnn::Mat integers(5);
    for (int i = 0; i < integers.w; i++)
        integers[i] = (float)i;

    return 0
           || test_cuda_exp(a, -1.f, 1.f, 0.f)
           || test_cuda_exp(b, -1.f, 1.f, 0.f)
           || test_cuda_exp(a, 2.f, 0.5f, -1.f)
           || test_cuda_exp(b, 2.f, 0.5f, -1.f)
           || test_cuda_exp(RandomMat(1), -1.f, -1.f, 0.5f)
           || test_cuda_exp(RandomMat(3, 2, 7, 5), 0.5f, -2.f, 0.125f)
           || test_cuda_exp(integers, 0.f, 1.f, 1.f)
           || test_cuda_exp(integers, -2.f, 1.f, 0.f);
}

int run()
{
    return test_cuda_exp_base_scale_shift();
}

} // namespace test_cuda_exp
#endif // NCNN_CUDA
