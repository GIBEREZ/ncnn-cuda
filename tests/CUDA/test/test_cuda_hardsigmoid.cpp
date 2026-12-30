// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_hardsigmoid {

using namespace cuda_test;

extern const char layer[] = "HardSigmoid";

static int test_cuda_hardsigmoid(const ncnn::Mat& a, float alpha, float beta)
{
    ncnn::ParamDict pd;
    pd.set(0, alpha);
    pd.set(1, beta);
    return test_layer(layer, pd, {}, a, "alpha=%g beta=%g", alpha, beta);
}

static int test_cuda_hardsigmoid_alpha_beta()
{
    const ncnn::Mat a = RandomMat(129);
    const ncnn::Mat b = RandomMat(7, 5, 3);

    return 0
           || test_cuda_hardsigmoid(a, 0.2f, 0.5f)
           || test_cuda_hardsigmoid(b, 0.2f, 0.5f)
           || test_cuda_hardsigmoid(a, 0.1f, 0.f)
           || test_cuda_hardsigmoid(b, 0.1f, 0.f);
}

int run()
{
    return test_cuda_hardsigmoid_alpha_beta()
           || test_layer(layer, {}, {}, make_input(ncnn::Mat(1), 0.f))
           || test_cuda_hardsigmoid(make_input(ncnn::Mat(33, 3), 4.f), 1.f / 6.f, 0.5f)
           || test_cuda_hardsigmoid(make_input(ncnn::Mat(9, 3, 5, 3), 4.f), 0.f, 0.25f)
           || test_cuda_hardsigmoid(make_input(ncnn::Mat(1025), 4.f), 0.25f, 0.5f);
}

} // namespace test_cuda_hardsigmoid
#endif // NCNN_CUDA
