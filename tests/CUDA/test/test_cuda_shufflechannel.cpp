// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_shufflechannel {

using namespace cuda_test;

extern const char layer[] = "ShuffleChannel";

static int test_cuda_shufflechannel(const ncnn::Mat& a, int group, int reverse)
{
    ncnn::ParamDict pd;
    pd.set(0, group);
    pd.set(1, reverse);
    return test_layer(layer, pd, {}, a, "group=%d reverse=%d", group, reverse);
}

static int test_cuda_shufflechannel_reverse()
{
    return 0
           || test_cuda_shufflechannel(RandomMat(7, 5, 12), 2, 0)
           || test_cuda_shufflechannel(RandomMat(7, 5, 12), 2, 1)
           || test_cuda_shufflechannel(RandomMat(1, 1, 6), 3, 0)
           || test_cuda_shufflechannel(RandomMat(17, 1, 6), 1, 0)
           || test_cuda_shufflechannel(RandomMat(5, 1, 6), 6, 1)
           || test_cuda_shufflechannel(make_input(ncnn::Mat(7, 3, 3, 15), 127.f), 3, 1)
           || test_cuda_shufflechannel(RandomMat(16, 5, 15), 3, 0);
}

int run()
{
    return test_cuda_shufflechannel_reverse();
}

} // namespace test_cuda_shufflechannel
#endif // NCNN_CUDA
