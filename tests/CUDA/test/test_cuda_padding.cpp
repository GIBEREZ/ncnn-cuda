// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_padding {

using namespace cuda_test;

extern const char layer[] = "Padding";

static int test_cuda_padding(const ncnn::Mat& a, int type)
{
    ncnn::ParamDict pd;
    pd.set(0, 1);
    pd.set(1, 2);
    pd.set(2, 1);
    pd.set(3, 1);
    pd.set(4, type);
    pd.set(5, 0.f);
    return test_layer(layer, pd, {}, a, "type=%d", type);
}

static int test_cuda_padding_type()
{
    return 0
           || test_cuda_padding(RandomMat(7, 5, 3), 0)
           || test_cuda_padding(RandomMat(7, 5, 3), 1)
           || test_cuda_padding(RandomMat(7, 5, 3), 2);
}

int run()
{
    return test_cuda_padding_type();
}

} // namespace test_cuda_padding
#endif // NCNN_CUDA
