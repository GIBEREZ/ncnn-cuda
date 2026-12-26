// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_shrink {

using namespace cuda_test;

extern const char layer[] = "Shrink";

static int test_cuda_shrink(const ncnn::Mat& a, float bias, float threshold)
{
    ncnn::ParamDict pd;
    pd.set(0, bias);
    pd.set(1, threshold);
    return test_layer(layer, pd, {}, a, "bias=%g threshold=%g", bias, threshold);
}

static int test_cuda_shrink_bias_threshold()
{
    const ncnn::Mat a = RandomMat(129);
    const ncnn::Mat b = RandomMat(7, 5, 3);

    return 0
           || test_cuda_shrink(a, 0.f, 0.5f)
           || test_cuda_shrink(b, 0.f, 0.5f)
           || test_cuda_shrink(a, 0.25f, 0.25f)
           || test_cuda_shrink(b, 0.25f, 0.25f);
}

int run()
{
    return test_cuda_shrink_bias_threshold();
}

} // namespace test_cuda_shrink
#endif // NCNN_CUDA
