// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_pixelshuffle(const ncnn::Mat& a, int upscale_factor, int mode)
{
    ncnn::ParamDict pd;
    pd.set(0, upscale_factor);
    pd.set(1, mode);

    std::vector<ncnn::Mat> weights(0);

    perf_layer("PixelShuffle", pd, weights, a, "upscale_factor=%d mode=%d", upscale_factor, mode);
}

int main()
{
    perf_pixelshuffle(PerfMat(56, 56, 256), 2, 0);
    perf_pixelshuffle(PerfMat(28, 28, 256), 2, 1);
    perf_pixelshuffle(PerfMat(7, 7, 64), 4, 0);
    perf_pixelshuffle(PerfMat(13, 7, 180), 3, 0);
    perf_pixelshuffle(PerfMat(5, 3, 64), 4, 1);
    perf_pixelshuffle(PerfMat(1, 1, 4), 2, 0);
    return 0;
}
