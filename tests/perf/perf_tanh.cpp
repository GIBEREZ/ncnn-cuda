// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_tanh(const ncnn::Mat& a)
{
    ncnn::ParamDict pd;
    std::vector<ncnn::Mat> weights(0);

    perf_layer("TanH", pd, weights, a, NULL);
}

int main()
{
    perf_tanh(PerfMat(1024));
    perf_tanh(PerfMat(256, 256));
    perf_tanh(PerfMat(56, 56, 64));
    perf_tanh(PerfMat(1024, 1024));

    return 0;
}
