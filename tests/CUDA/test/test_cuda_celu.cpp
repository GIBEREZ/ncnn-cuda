// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_celu {

using namespace cuda_test;

extern const char layer[] = "CELU";

static int test_cuda_celu(const ncnn::Mat& a, float alpha)
{
    ncnn::ParamDict pd;
    pd.set(0, alpha);
    return test_layer(layer, pd, {}, a, "alpha=%g", alpha);
}

static int test_cuda_celu_alpha()
{
    const ncnn::Mat a = RandomMat(129);
    const ncnn::Mat b = RandomMat(7, 5, 3);

    return 0
           || test_cuda_celu(a, 0.5f)
           || test_cuda_celu(b, 0.5f)
           || test_cuda_celu(a, 1.f)
           || test_cuda_celu(b, 1.f);
}

int run()
{
    return test_cuda_celu_alpha()
           || test_layer(layer, {}, {}, make_input(ncnn::Mat(1), 0.f))
           || test_cuda_celu(make_input(ncnn::Mat(33, 3), 4.f), 0.1f)
           || test_cuda_celu(make_input(ncnn::Mat(9, 3, 5, 3), 0.5f), -1.f)
           || test_cuda_celu(make_input(ncnn::Mat(1025), 0.25f), 4.f);
}

} // namespace test_cuda_celu
#endif // NCNN_CUDA
