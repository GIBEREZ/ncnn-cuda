// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_permute {

using namespace cuda_test;

extern const char layer[] = "Permute";

static int test_cuda_permute(const ncnn::Mat& a, int order)
{
    ncnn::ParamDict pd;
    pd.set(0, order);
    return test_layer(layer, pd, {}, a, "order=%d", order);
}

static int test_cuda_permute_order()
{
    return 0
           || test_cuda_permute(RandomMat(7, 5), 1)
           || test_cuda_permute(RandomMat(7, 5, 3), 0)
           || test_cuda_permute(RandomMat(7, 5, 3), 1)
           || test_cuda_permute(RandomMat(7, 5, 3), 2)
           || test_cuda_permute(RandomMat(7, 5, 3), 3)
           || test_cuda_permute(RandomMat(7, 5, 3), 4)
           || test_cuda_permute(RandomMat(7, 5, 3), 5)
           || test_cuda_permute(RandomMat(7, 5, 3, 2), 23);
}

int run()
{
    if (test_cuda_permute_order()) return 1;

    const ncnn::Mat volume = make_input(ncnn::Mat(9, 7, 3, 5), 127.f);
    for (int order = 0; order < 24; ++order)
        if (test_cuda_permute(volume, order)) return 1;
    return 0
           || test_cuda_permute(RandomMat(1), 0)
           || test_cuda_permute(RandomMat(33, 17), 1)
           || test_cuda_permute(RandomMat(32, 7, 5), 2)
           || test_cuda_permute(RandomMat(32, 1, 7), 2)
           || test_cuda_permute(RandomMat(11, 13, 17), 3)
           || test_cuda_permute(RandomMat(11, 13, 17), 4)
           || test_cuda_permute(RandomMat(11, 13, 17), 5);
}

} // namespace test_cuda_permute
#endif // NCNN_CUDA
