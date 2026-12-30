// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_diag {

using namespace cuda_test;

extern const char layer[] = "Diag";

static int test_cuda_diag(const ncnn::Mat& a, int diagonal)
{
    ncnn::ParamDict pd;
    pd.set(0, diagonal);
    return test_layer(layer, pd, {}, a, "diagonal=%d", diagonal);
}

int run()
{
    return 0
           || test_cuda_diag(RandomMat(62), 1)
           || test_cuda_diag(RandomMat(64), 0)
           || test_cuda_diag(RandomMat(63), -1)
           || test_cuda_diag(RandomMat(65), -11)
           || test_cuda_diag(RandomMat(67), 13)
           || test_cuda_diag(RandomMat(1), -128)
           || test_cuda_diag(RandomMat(1), 128)
           || test_cuda_diag(RandomMat(255), 0)
           || test_cuda_diag(RandomMat(1), 0)
           || test_cuda_diag(RandomMat(17), 3)
           || test_cuda_diag(RandomMat(5), -4)
           || test_cuda_diag(RandomMat(1, 1), 0)
           || test_cuda_diag(RandomMat(5, 11), -10)
           || test_cuda_diag(RandomMat(11, 5), 9)
           || test_cuda_diag(RandomMat(4, 7), -2)
           || test_cuda_diag(RandomMat(7, 5), 7)
           || test_cuda_diag(RandomMat(7, 5), -5);
}

} // namespace test_cuda_diag
#endif // NCNN_CUDA
