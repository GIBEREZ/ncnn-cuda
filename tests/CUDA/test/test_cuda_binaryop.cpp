// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_binaryop {

using namespace cuda_test;

extern const char layer[] = "BinaryOp";

static int test_cuda_binaryop(const ncnn::Mat& a, const ncnn::Mat& b, int op)
{
    ncnn::ParamDict pd;
    pd.set(0, op);
    return test_layer(layer, pd, {}, {a, b}, 1, "op=%d", op);
}

static int test_cuda_binaryop_operation()
{
    const ncnn::Mat a = RandomMat(7, 5, 3);
    const ncnn::Mat b = make_input(ncnn::Mat(7, 5, 3), 0.25f, 1.f);

    return 0
           || test_cuda_binaryop(a, b, 0)
           || test_cuda_binaryop(a, b, 1)
           || test_cuda_binaryop(a, b, 2)
           || test_cuda_binaryop(a, b, 3)
           || test_cuda_binaryop(a, b, 4)
           || test_cuda_binaryop(a, b, 5);
}

static int test_cuda_binaryop_broadcast()
{
    return 0
           || test_cuda_binaryop(RandomMat(7, 5, 3), RandomMat(1), 0)
           || test_cuda_binaryop(RandomMat(7, 5, 3), RandomMat(1, 1, 3), 2);
}

int run()
{
    return 0
           || test_cuda_binaryop_operation()
           || test_cuda_binaryop_broadcast();
}

} // namespace test_cuda_binaryop
#endif // NCNN_CUDA
