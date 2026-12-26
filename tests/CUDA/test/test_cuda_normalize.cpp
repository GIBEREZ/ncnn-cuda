// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_normalize {

using namespace cuda_test;

extern const char layer[] = "Normalize";

static int test_cuda_normalize(const ncnn::Mat& a, int spatial, int channel, int shared)
{
    const int size = shared ? 1 : a.c;
    ncnn::ParamDict pd;
    pd.set(0, spatial);
    pd.set(1, shared);
    pd.set(2, 0.001f);
    pd.set(3, size);
    pd.set(4, channel);
    const auto scale = make_input(ncnn::Mat(size), 0.25f, 1.f);
    return test_layer(layer, pd, {scale}, a, "spatial=%d channel=%d shared=%d", spatial, channel, shared);
}

static int test_cuda_normalize_axes()
{
    return 0
           || test_cuda_normalize(RandomMat(9, 5, 7), 1, 0, 0)
           || test_cuda_normalize(RandomMat(9, 5, 7), 0, 1, 0)
           || test_cuda_normalize(RandomMat(9, 5, 7), 1, 1, 1);
}

int run()
{
    return test_cuda_normalize_axes();
}

} // namespace test_cuda_normalize
#endif // NCNN_CUDA
