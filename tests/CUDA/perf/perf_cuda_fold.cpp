// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_fold {

using namespace cuda_test;

extern const char layer[] = "Fold";

static ncnn::ParamDict geometry(int w, int h, int kw, int kh, int dx, int dy, int sx, int sy,
                                int left, int right, int top, int bottom)
{
    ncnn::ParamDict pd;
    pd.set(1, kw);
    pd.set(11, kh);
    pd.set(2, dx);
    pd.set(12, dy);
    pd.set(3, sx);
    pd.set(13, sy);
    pd.set(4, left);
    pd.set(15, right);
    pd.set(14, top);
    pd.set(16, bottom);
    pd.set(20, w);
    pd.set(21, h);
    return pd;
}

static void perf_fold(int w, int h, int c, int kw, int kh, int dx, int dy, int sx, int sy,
                     int left, int right, int top, int bottom)
{
    const int nx = (w + left + right - 1 - (kw - 1) * dx) / sx + 1;
    const int ny = (h + top + bottom - 1 - (kh - 1) * dy) / sy + 1;
    const ncnn::ParamDict pd = geometry(w, h, kw, kh, dx, dy, sx, sy, left, right, top, bottom);
    perf_layer(layer, pd, {}, RandomMat(nx * ny, c * kw * kh),
                      "output=%dx%dx%d kernel=%dx%d dilation=%dx%d stride=%dx%d pad=%d,%d,%d,%d",
                      w, h, c, kw, kh, dx, dy, sx, sy, left, right, top, bottom);
}

int run()
{
    perf_fold(22, 22, 12, 3, 3, 1, 1, 1, 1, 0, 0, 0, 0);
    perf_fold(112, 112, 32, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0);
    perf_fold(112, 112, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1);
    perf_fold(225, 223, 16, 3, 3, 1, 1, 2, 2, 1, 1, 1, 1);
    perf_fold(55, 57, 32, 3, 3, 2, 2, 1, 1, 2, 2, 2, 2);
    perf_fold(128, 128, 16, 5, 5, 1, 1, 1, 1, 2, 2, 2, 2);
    perf_fold(224, 224, 3, 16, 16, 1, 1, 16, 16, 0, 0, 0, 0);
    perf_fold(83, 57, 13, 4, 2, 2, 1, 3, 2, 2, 4, 3, 1);
    return 0;
}

} // namespace perf_cuda_fold
#endif // NCNN_CUDA
