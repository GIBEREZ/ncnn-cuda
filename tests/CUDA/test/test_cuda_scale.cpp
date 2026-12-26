// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_scale {

using namespace cuda_test;

extern const char layer[] = "Scale";

static int test_cuda_scale(const ncnn::Mat& a, int bias)
{
    ncnn::ParamDict pd;
    pd.set(0, a.c);
    pd.set(1, bias);
    std::vector<ncnn::Mat> weights = {RandomMat(a.c)};
    if (bias) weights.push_back(RandomMat(a.c));
    return test_layer(layer, pd, weights, a, "bias=%d", bias);
}

static int test_cuda_scale_bias()
{
    return 0
           || test_cuda_scale(RandomMat(7, 3, 5), 0)
           || test_cuda_scale(RandomMat(7, 3, 5), 1)
           || test_cuda_scale(RandomMat(5, 3, 2, 4), 1);
}

int run()
{
    return test_cuda_scale_bias();
}

} // namespace test_cuda_scale
#endif // NCNN_CUDA
