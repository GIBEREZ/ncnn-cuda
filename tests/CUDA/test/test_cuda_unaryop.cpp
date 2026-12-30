// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_unaryop {

using namespace cuda_test;

extern const char layer[] = "UnaryOp";

static int test_cuda_unaryop(int op)
{
    // Choose inputs inside the valid domain of each operation.
    const float center = op == 25 ? 1.5f : 0.5f;
    const auto input = make_input(ncnn::Mat(7, 5, 3), 0.25f, center);
    ncnn::ParamDict pd;
    pd.set(0, op);
    return test_layer(layer, pd, {}, input, "op=%d", op);
}

static int test_cuda_unaryop_operation()
{
    return 0
           || test_cuda_unaryop(0)
           || test_cuda_unaryop(1)
           || test_cuda_unaryop(2)
           || test_cuda_unaryop(3)
           || test_cuda_unaryop(4)
           || test_cuda_unaryop(5)
           || test_cuda_unaryop(6)
           || test_cuda_unaryop(7)
           || test_cuda_unaryop(8)
           || test_cuda_unaryop(9)
           || test_cuda_unaryop(10)
           || test_cuda_unaryop(11)
           || test_cuda_unaryop(12)
           || test_cuda_unaryop(13)
           || test_cuda_unaryop(14)
           || test_cuda_unaryop(15)
           || test_cuda_unaryop(16)
           || test_cuda_unaryop(17)
           || test_cuda_unaryop(18)
           || test_cuda_unaryop(19)
           || test_cuda_unaryop(20)
           || test_cuda_unaryop(21)
           || test_cuda_unaryop(22)
           || test_cuda_unaryop(23)
           || test_cuda_unaryop(24)
           || test_cuda_unaryop(25)
           || test_cuda_unaryop(26)
           || test_cuda_unaryop(27);
}

int run()
{
    int ret = test_cuda_unaryop_operation();
    for (int op : {5, 6, 7, 8, 16, 17})
    {
        ncnn::ParamDict pd;
        pd.set(0, op);
        ret |= test_layer(layer, pd, {}, make_input(ncnn::Mat(1), 0.f, 1.f), "op=%d", op);
        ret |= test_layer(layer, pd, {}, make_input(ncnn::Mat(32, 5, 3, 7), 0.999f, 1.01f), "op=%d", op);
        if (op == 7 || op == 16)
            ret |= test_layer(layer, pd, {}, make_input(ncnn::Mat(129), 9.f), "op=%d", op);
    }
    for (int op : {0, 1, 2, 3, 4, 18, 19, 20})
    {
        ncnn::ParamDict pd;
        pd.set(0, op);
        ret |= test_layer(layer, pd, {}, make_input(ncnn::Mat(129), 4.f), "op=%d signed input", op);
    }
    return ret;
}

} // namespace test_cuda_unaryop
#endif // NCNN_CUDA
