// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_squeeze {

using namespace cuda_test;

extern const char layer[] = "Squeeze";

static void perf_squeeze(const ncnn::Mat& a, const ncnn::Mat& axes, int flags = 0)
{
    ncnn::ParamDict pd;
    pd.set(0, flags & 1);
    pd.set(1, (flags >> 1) & 1);
    pd.set(11, (flags >> 2) & 1);
    pd.set(2, (flags >> 3) & 1);
    if (!axes.empty()) pd.set(3, axes);
    perf_layer(layer, pd, {}, a, "flags=%d axes=%d first=%d", flags, axes.w, axes.empty() ? 0 : ((const int*)axes)[0]);
}

int run()
{
    perf_squeeze(make_input(ncnn::Mat(1024, 1, 128), 3.f), IntArray(1));
    perf_squeeze(make_input(ncnn::Mat(513, 1, 1024), 3.f), IntArray(1));
    perf_squeeze(make_input(ncnn::Mat(63, 63, 16, 1), 3.f), IntArray(0));
    return 0;
}

} // namespace perf_cuda_squeeze
#endif // NCNN_CUDA
