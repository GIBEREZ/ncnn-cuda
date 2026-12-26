// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_normalize {

using namespace cuda_test;

extern const char layer[] = "Normalize";

static void perf_normalize(const ncnn::Mat& a, int spatial, int channel, int shared)
{
    const int size = shared ? 1 : a.c;
    ncnn::ParamDict pd;
    pd.set(0, spatial);
    pd.set(1, shared);
    pd.set(2, 0.001f);
    pd.set(3, size);
    pd.set(4, channel);
    const auto scale = make_input(ncnn::Mat(size), 0.25f, 1.f);
    perf_layer(layer, pd, {scale}, a, "spatial=%d channel=%d shared=%d", spatial, channel, shared);
}

int run()
{
    perf_normalize(RandomMat(55, 55, 64), 1, 0, 0);
    perf_normalize(RandomMat(28, 28, 128), 0, 1, 1);

    return 0;
}

} // namespace perf_cuda_normalize
#endif // NCNN_CUDA
