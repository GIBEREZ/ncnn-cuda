// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_hardswish {

using namespace cuda_test;

extern const char layer[] = "HardSwish";

static int test_cuda_hardswish(const ncnn::Mat& a, float alpha, float beta)
{
    ncnn::ParamDict pd;
    pd.set(0, alpha);
    pd.set(1, beta);
    return test_layer(layer, pd, {}, a, "alpha=%g beta=%g", alpha, beta);
}

static int test_cuda_hardswish_alpha_beta()
{
    const ncnn::Mat a = RandomMat(129);
    const ncnn::Mat b = RandomMat(7, 5, 3);

    return 0
           || test_cuda_hardswish(a, 0.2f, 0.5f)
           || test_cuda_hardswish(b, 0.2f, 0.5f)
           || test_cuda_hardswish(a, 0.125f, 0.25f)
           || test_cuda_hardswish(b, 0.125f, 0.25f);
}

int run()
{
    return test_cuda_hardswish_alpha_beta();
}

} // namespace test_cuda_hardswish
#endif // NCNN_CUDA
