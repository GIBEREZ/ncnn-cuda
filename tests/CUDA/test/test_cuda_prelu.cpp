// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_prelu {

using namespace cuda_test;

extern const char layer[] = "PReLU";

static int test_cuda_prelu(const ncnn::Mat& a, int slopes)
{
    ncnn::ParamDict pd;
    pd.set(0, slopes);
    return test_layer(layer, pd, {make_input(ncnn::Mat(slopes), 0.125f, 0.25f)}, a, "slopes=%d", slopes);
}

static int test_cuda_prelu_shared()
{
    return 0
           || test_cuda_prelu(RandomMat(17), 1)
           || test_cuda_prelu(RandomMat(7, 3, 5), 1);
}

static int test_cuda_prelu_per_channel()
{
    return 0
           || test_cuda_prelu(RandomMat(7, 3, 5), 5)
           || test_cuda_prelu(RandomMat(5, 3, 2, 4), 4);
}

int run()
{
    return 0
           || test_cuda_prelu_shared()
           || test_cuda_prelu_per_channel();
}

} // namespace test_cuda_prelu
#endif // NCNN_CUDA
