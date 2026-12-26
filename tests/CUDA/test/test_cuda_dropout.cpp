// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_dropout {

using namespace cuda_test;

extern const char layer[] = "Dropout";

static int test_cuda_dropout(const ncnn::Mat& a, float scale)
{
    ncnn::ParamDict pd;
    pd.set(0, scale);
    return test_layer(layer, pd, {}, a, "scale=%g", scale);
}

static int test_cuda_dropout_scale()
{
    const ncnn::Mat a = RandomMat(129);
    const ncnn::Mat b = RandomMat(7, 5, 3);

    return 0
           || test_cuda_dropout(a, 1.f)
           || test_cuda_dropout(b, 1.f)
           || test_cuda_dropout(a, 0.25f)
           || test_cuda_dropout(b, 0.25f);
}

int run()
{
    return test_cuda_dropout_scale();
}

} // namespace test_cuda_dropout
#endif // NCNN_CUDA
