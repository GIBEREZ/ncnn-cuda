// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause
//
// CUDA implementation by GIBEREZ.

#include "perfutil.h"

static void perf_swish(const ncnn::Mat& a)
{
    ncnn::ParamDict pd;
    std::vector<ncnn::Mat> weights(0);

    perf_layer("Swish", pd, weights, a, NULL);
}

int main()
{
    perf_swish(PerfMat(127));
    perf_swish(PerfMat(56, 56, 64));
    perf_swish(PerfMat(80, 80, 64));
    perf_swish(PerfMat(40, 40, 128));
    perf_swish(PerfMat(20, 20, 256));
    perf_swish(PerfMat(79, 79, 31));
    perf_swish(PerfMat(320, 320, 3));

    return 0;
}
