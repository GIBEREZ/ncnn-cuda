// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_copyto {

using namespace cuda_test;

extern const char layer[] = "CopyTo";

static void perf_copyto(const ncnn::Mat& a, const ncnn::Mat& b, int x, int y, int z, int q, bool slice = false)
{
    ncnn::ParamDict pd;
    if (slice)
    {
        pd.set(9, IntArray(y, x));
        pd.set(11, IntArray(-2, -1));
    }
    else
    {
        pd.set(0, x);
        pd.set(1, y);
        pd.set(13, z);
        pd.set(2, q);
    }
    perf_layer(layer, pd, {}, {a, b}, 1, "x=%d y=%d z=%d q=%d slice=%d", x, y, z, q, (int)slice);
}

int run()
{
    perf_copyto(make_input(ncnn::Mat(224, 224, 3), 3.f), make_input(ncnn::Mat(128, 128, 3), 3.f), 32, 48, 0, 0);
    perf_copyto(make_input(ncnn::Mat(127, 125, 31), 3.f), make_input(ncnn::Mat(63, 63, 11), 3.f), 5, 7, 0, 5);
    perf_copyto(make_input(ncnn::Mat(64, 64, 8, 32), 3.f), make_input(ncnn::Mat(32, 32, 3, 7), 3.f), 16, 8, 2, 16);
    return 0;
}

} // namespace perf_cuda_copyto
#endif // NCNN_CUDA
