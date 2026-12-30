// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_input {

using namespace cuda_test;

extern const char layer[] = "Input";

static int test_cuda_input(const ncnn::Mat& a)
{
    ncnn::ParamDict pd;
    pd.set(0, a.w);
    pd.set(1, a.h);
    pd.set(11, a.d);
    pd.set(2, a.c);
    return test_layer(layer, pd, {}, a, "dims=%d", a.dims);
}

int run()
{
    return 0
           || test_cuda_input(RandomMat(1))
           || test_cuda_input(RandomMat(61))
           || test_cuda_input(RandomMat(7, 5))
           || test_cuda_input(RandomMat(9, 11, 13))
           || test_cuda_input(RandomMat(3, 2, 5, 7));
}

} // namespace test_cuda_input
#endif // NCNN_CUDA
