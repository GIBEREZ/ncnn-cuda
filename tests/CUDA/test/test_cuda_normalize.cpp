// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_normalize {

using namespace cuda_test;

extern const char layer[] = "Normalize";

static int test_cuda_normalize(const ncnn::Mat& a, int spatial, int channel, int shared, int mode = 0)
{
    const int size = shared ? 1 : a.c;
    ncnn::ParamDict pd;
    pd.set(0, spatial);
    pd.set(1, shared);
    pd.set(2, 0.001f);
    pd.set(3, size);
    pd.set(4, channel);
    pd.set(9, mode);
    const auto scale = make_input(ncnn::Mat(size), 0.25f, 1.f);
    return test_layer(layer, pd, {scale}, a, "spatial=%d channel=%d shared=%d mode=%d", spatial, channel, shared, mode);
}

static int test_cuda_normalize_axes()
{
    return 0
           || test_cuda_normalize(RandomMat(9, 5, 7), 1, 0, 0)
           || test_cuda_normalize(RandomMat(9, 5, 7), 0, 1, 0)
           || test_cuda_normalize(RandomMat(9, 5, 7), 1, 1, 1)
           || test_cuda_normalize(RandomMat(31, 7, 9), 0, 1, 1)
           || test_cuda_normalize(RandomMat(15, 13, 63), 0, 1, 0)
           || test_cuda_normalize(RandomMat(16, 16, 64), 0, 1, 1, 2)
           || test_cuda_normalize(RandomMat(17, 13, 65), 0, 1, 1, 1)
           || test_cuda_normalize(RandomMat(23, 13, 127), 0, 1, 0)
           || test_cuda_normalize(RandomMat(28, 28, 128), 0, 1, 1)
           || test_cuda_normalize(RandomMat(28, 28, 128), 0, 1, 1, 1)
           || test_cuda_normalize(RandomMat(17, 13, 129), 0, 1, 0, 2)
           || test_cuda_normalize(RandomMat(14, 14, 8, 64), 0, 1, 1, 2)
           || test_cuda_normalize(RandomMat(55, 55, 19), 1, 0, 0);
}

int run()
{
    int ret = test_cuda_normalize_axes();
    for (int mode = 0; mode < 3; mode++)
    {
        for (int shared = 0; shared <= 1; shared++)
        {
            const ncnn::Mat a = RandomMat(7, 5, 3, 9);
            ret |= test_cuda_normalize(a, 1, 0, shared, mode);
            ret |= test_cuda_normalize(a, 0, 1, shared, mode);
            ret |= test_cuda_normalize(a, 1, 1, shared, mode);
        }
        // Include a zero vector and values on both sides of the epsilon clamp.
        ret |= test_cuda_normalize(make_input(ncnn::Mat(17, 9, 1), 0.05f), 0, 1, 1, mode);
    }
    ret |= test_cuda_normalize(RandomMat(1, 1, 1), 1, 1, 1);
    ret |= test_cuda_normalize(RandomMat(28, 28, 128), 1, 0, 0, 1);
    ret |= test_cuda_normalize(RandomMat(14, 14, 8, 64), 1, 0, 0, 2);
    ret |= test_cuda_normalize(RandomMat(56, 56, 64), 1, 0, 0);
    ret |= test_cuda_normalize(RandomMat(56, 56, 64), 1, 1, 1);
    return ret;
}

} // namespace test_cuda_normalize
#endif // NCNN_CUDA
