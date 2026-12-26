// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_selu {

using namespace cuda_test;

extern const char layer[] = "SELU";

static int test_cuda_selu(const ncnn::Mat& a, float alpha, float lambda)
{
    ncnn::ParamDict pd;
    pd.set(0, alpha);
    pd.set(1, lambda);
    return test_layer(layer, pd, {}, a, "alpha=%g lambda=%g", alpha, lambda);
}

static int test_cuda_selu_alpha_lambda()
{
    const ncnn::Mat a = RandomMat(129);
    const ncnn::Mat b = RandomMat(7, 5, 3);

    return 0
           || test_cuda_selu(a, 1.67326324f, 1.05070099f)
           || test_cuda_selu(b, 1.67326324f, 1.05070099f)
           || test_cuda_selu(a, 1.f, 0.5f)
           || test_cuda_selu(b, 1.f, 0.5f);
}

int run()
{
    return test_cuda_selu_alpha_lambda();
}

} // namespace test_cuda_selu
#endif // NCNN_CUDA
