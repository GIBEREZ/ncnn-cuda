// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_flip {

using namespace cuda_test;

extern const char layer[] = "Flip";

static void perf_flip(const ncnn::Mat& a, const ncnn::Mat& axes)
{
    ncnn::ParamDict pd;
    if (!axes.empty()) pd.set(0, axes);
    int mask = 0;
    for (int i = 0; i < axes.w; ++i)
    {
        const int axis = ((const int*)axes)[i];
        mask |= 1 << (axis < 0 ? a.dims + axis : axis);
    }
    perf_layer(layer, pd, {}, a, "axis_mask=%d", mask);
}

int run()
{
    perf_flip(make_input(ncnn::Mat(224, 224, 3), 3.f), IntArray(2));
    perf_flip(make_input(ncnn::Mat(127, 125, 31), 3.f), IntArray(0, -1));
    perf_flip(make_input(ncnn::Mat(64, 64, 8, 32), 3.f), IntArray(1, 2));
    return 0;
}

} // namespace perf_cuda_flip
#endif // NCNN_CUDA
