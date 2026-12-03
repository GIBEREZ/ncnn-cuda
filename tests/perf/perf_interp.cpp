// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_interp_nearest_2x(int w, int h, int c)
{
    ncnn::ParamDict pd;
    pd.set(0, 1);
    pd.set(1, 2.f);
    pd.set(2, 2.f);
    pd.set(3, 0);
    pd.set(4, 0);

    std::vector<ncnn::Mat> weights(0);
    perf_layer("Interp", pd, weights, PerfMat(w, h, c), "nearest 2x");
}

static void perf_interp_bilinear_2x(int w, int h, int c)
{
    ncnn::ParamDict pd;
    pd.set(0, 2);
    pd.set(1, 2.f);
    pd.set(2, 2.f);
    pd.set(3, 0);
    pd.set(4, 0);

    std::vector<ncnn::Mat> weights(0);
    perf_layer("Interp", pd, weights, PerfMat(w, h, c), "bilinear 2x");
}

static void perf_interp_bicubic_2x(int w, int h, int c)
{
    ncnn::ParamDict pd;
    pd.set(0, 3);
    pd.set(1, 2.f);
    pd.set(2, 2.f);
    pd.set(3, 0);
    pd.set(4, 0);

    std::vector<ncnn::Mat> weights(0);
    perf_layer("Interp", pd, weights, PerfMat(w, h, c), "bicubic 2x");
}

int main()
{
    // Non-uniform small case
    perf_interp_nearest_2x(31, 35, 3);

    // YOLOv8n FPN/PAN nearest upsampling tensors
    perf_interp_nearest_2x(80, 80, 64);
    perf_interp_nearest_2x(40, 40, 128);
    perf_interp_nearest_2x(20, 20, 256);

    // Large source-image upsampling
    perf_interp_nearest_2x(640, 640, 3);

    // Other supported FP32 interpolation modes
    perf_interp_bilinear_2x(80, 80, 64);
    perf_interp_bicubic_2x(20, 20, 64);

    return 0;
}
