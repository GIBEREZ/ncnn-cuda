// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_matmul {

using namespace cuda_test;

extern const char layer[] = "MatMul";

static int test_cuda_matmul(int m, int n, int k, int trans_b)
{
    ncnn::ParamDict pd;
    pd.set(0, trans_b);
    const ncnn::Mat a = make_input(ncnn::Mat(k, m), 0.25f);
    const ncnn::Mat b = make_input(trans_b ? ncnn::Mat(k, n) : ncnn::Mat(n, k), 0.25f, 0.f, 13);
    return test_layer(layer, pd, {}, {a, b}, 1, "transB=%d", trans_b);
}

static int test_cuda_matmul_transpose()
{
    return 0
           || test_cuda_matmul(1, 5, 7, 0)
           || test_cuda_matmul(7, 5, 13, 0)
           || test_cuda_matmul(7, 5, 13, 1)
           || test_cuda_matmul(16, 32, 64, 1);
}

int run()
{
    return test_cuda_matmul_transpose();
}

} // namespace test_cuda_matmul
#endif // NCNN_CUDA
