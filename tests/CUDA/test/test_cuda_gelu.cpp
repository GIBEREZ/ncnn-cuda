// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_gelu {

using namespace cuda_test;

extern const char layer[] = "GELU";

static int test_cuda_gelu(const ncnn::Mat& a, int fast)
{
    ncnn::ParamDict pd;
    pd.set(0, fast);
    return test_layer(layer, pd, {}, a, "fast=%d", fast);
}

static int test_cuda_gelu_fast()
{
    const ncnn::Mat a = RandomMat(129);
    const ncnn::Mat b = RandomMat(7, 5, 3);

    return 0
           || test_cuda_gelu(a, 0)
           || test_cuda_gelu(b, 0)
           || test_cuda_gelu(a, 1)
           || test_cuda_gelu(b, 1);
}

int run()
{
    return test_cuda_gelu_fast();
}

} // namespace test_cuda_gelu
#endif // NCNN_CUDA
