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
    const int count = a.dims == 1 ? a.w : a.dims == 2 ? a.h : a.c;
    pd.set(0, count);
    pd.set(1, bias);
    std::vector<ncnn::Mat> weights = {RandomMat(count)};
    if (bias) weights.push_back(RandomMat(count));
    return test_layer(layer, pd, weights, a, "bias=%d", bias);
}

static int test_dynamic_scale(const ncnn::Mat& a)
{
    ncnn::ParamDict pd;
    pd.set(0, -233);
    const int count = a.dims == 1 ? a.w : a.dims == 2 ? a.h : a.c;
    return test_layer(layer, pd, {}, {a, RandomMat(count)}, 2, "dynamic");
}

static int test_cuda_scale_bias()
{
    return 0
           || test_cuda_scale(RandomMat(7, 3, 5), 0)
           || test_cuda_scale(RandomMat(7, 3, 5), 1)
           || test_cuda_scale(RandomMat(5, 3, 2, 4), 1)
           || test_cuda_scale(RandomMat(257), 1)
           || test_cuda_scale(RandomMat(4096), 0)
           || test_cuda_scale(RandomMat(129, 7), 1)
           || test_cuda_scale(RandomMat(14, 14, 16), 1)
           || test_cuda_scale(RandomMat(511, 1, 7), 1)
           || test_cuda_scale(RandomMat(512, 1, 7), 0)
           || test_cuda_scale(RandomMat(513, 1, 7), 1)
           || test_cuda_scale(RandomMat(56, 56, 64), 0)
           || test_cuda_scale(RandomMat(56, 56, 64), 1)
           || test_dynamic_scale(RandomMat(127))
           || test_dynamic_scale(RandomMat(19, 15))
           || test_dynamic_scale(RandomMat(3, 5, 13))
           || test_dynamic_scale(RandomMat(3, 5, 3, 13));
}

int run()
{
    return test_cuda_scale_bias();
}

} // namespace test_cuda_scale
#endif // NCNN_CUDA
