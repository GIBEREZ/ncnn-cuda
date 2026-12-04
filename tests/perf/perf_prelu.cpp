// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_prelu(const ncnn::Mat& a, int num_slope)
{
    ncnn::ParamDict pd;
    pd.set(0, num_slope);

    std::vector<ncnn::Mat> weights(1);
    weights[0] = PerfMat(num_slope, 0.1f);

    perf_layer("PReLU", pd, weights, a, "num_slope=%d", num_slope);
}

int main()
{
    perf_prelu(PerfMat(56, 56, 64, -0.01f), 64);
    perf_prelu(PerfMat(56, 56, 64, -0.01f), 1);
    perf_prelu(PerfMat(28, 28, 128, -0.01f), 128);
    perf_prelu(PerfMat(14, 14, 256, -0.01f), 256);
    perf_prelu(PerfMat(7, 7, 512, -0.01f), 512);
    perf_prelu(PerfMat(112, 112, 32, -0.01f), 32);
    perf_prelu(PerfMat(224, 224, 3, -0.01f), 3);
    perf_prelu(PerfMat(128, 512, -0.01f), 512);
    perf_prelu(PerfMat(1048576, -0.01f), 1);
    perf_prelu(PerfMat(14, 14, 4, 64, -0.01f), 64);

    return 0;
}
