// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_bias {

using namespace cuda_test;

extern const char layer[] = "Bias";

static int test_cuda_bias(const ncnn::Mat& a)
{
    ncnn::ParamDict pd;
    pd.set(0, a.c);
    return test_layer(layer, pd, {RandomMat(a.c)}, a, "channels=%d", a.c);
}

static int test_cuda_bias_channels()
{
    return 0
           || test_cuda_bias(RandomMat(7, 5, 1))
           || test_cuda_bias(RandomMat(9, 3, 5))
           || test_cuda_bias(RandomMat(5, 3, 2, 4));
}

int run()
{
    return test_cuda_bias_channels();
}

} // namespace test_cuda_bias
#endif // NCNN_CUDA
