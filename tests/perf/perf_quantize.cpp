// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_quantize(const ncnn::Mat& a, int scale_data_size)
{
    ncnn::ParamDict pd;
    pd.set(0, scale_data_size);

    std::vector<ncnn::Mat> weights(1);
    weights[0] = PerfMat(scale_data_size, 0.01f);

    perf_layer("Quantize", pd, weights, a, "scale_data_size=%d", scale_data_size);
}

int main()
{
    perf_quantize(PerfMat(56, 56, 64, -0.01f), 64);
    perf_quantize(PerfMat(56, 56, 64, -0.01f), 1);
    perf_quantize(PerfMat(28, 28, 128, -0.01f), 128);
    perf_quantize(PerfMat(14, 14, 256, -0.01f), 256);
    perf_quantize(PerfMat(7, 7, 512, -0.01f), 512);
    perf_quantize(PerfMat(112, 112, 32, -0.01f), 32);
    perf_quantize(PerfMat(224, 224, 3, -0.01f), 3);
    perf_quantize(PerfMat(128, 512, -0.01f), 512);
    perf_quantize(PerfMat(1048576, -0.01f), 1);
    perf_quantize(PerfMat(14, 14, 4, 64, -0.01f), 64);

    return 0;
}
