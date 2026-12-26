// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_elu {

using namespace cuda_test;

extern const char layer[] = "ELU";

static int test_cuda_elu(const ncnn::Mat& a, float alpha)
{
    ncnn::ParamDict pd;
    pd.set(0, alpha);
    return test_layer(layer, pd, {}, a, "alpha=%g", alpha);
}

static int test_cuda_elu_alpha()
{
    const ncnn::Mat a = RandomMat(129);
    const ncnn::Mat b = RandomMat(7, 5, 3);

    return 0
           || test_cuda_elu(a, 0.1f)
           || test_cuda_elu(b, 0.1f)
           || test_cuda_elu(a, 1.f)
           || test_cuda_elu(b, 1.f);
}

int run()
{
    return test_cuda_elu_alpha();
}

} // namespace test_cuda_elu
#endif // NCNN_CUDA
