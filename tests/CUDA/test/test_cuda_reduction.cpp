// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_reduction {

using namespace cuda_test;

extern const char layer[] = "Reduction";

static int test_cuda_reduction(const ncnn::Mat& a, int op, int keepdims)
{
    ncnn::ParamDict pd;
    pd.set(0, op);
    pd.set(1, 1);
    pd.set(2, 1.f);
    pd.set(4, keepdims);
    return test_layer(layer, pd, {}, a, "op=%d keepdims=%d", op, keepdims);
}

static int test_cuda_reduction_operation()
{
    return 0
           || test_cuda_reduction(RandomMat(127), 0, 0)
           || test_cuda_reduction(RandomMat(7, 5, 3), 3, 0)
           || test_cuda_reduction(RandomMat(7, 5, 3), 4, 1)
           || test_cuda_reduction(RandomMat(7, 5, 3), 5, 1);
}

int run()
{
    return test_cuda_reduction_operation();
}

} // namespace test_cuda_reduction
#endif // NCNN_CUDA
