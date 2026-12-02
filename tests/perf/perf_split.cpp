// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_split(const ncnn::Mat& a, int top_blob_count)
{
    ncnn::ParamDict pd;
    std::vector<ncnn::Mat> weights(0);
    std::vector<ncnn::Mat> inputs(1);
    inputs[0] = a;

    perf_layer("Split", pd, weights, inputs, top_blob_count, "outputs=%d", top_blob_count);
}

int main()
{
    perf_split(PerfMat(20, 20, 64), 2);
    perf_split(PerfMat(40, 40, 128), 3);
    perf_split(PerfMat(640, 640, 64), 4);
    perf_split(PerfMat(80, 80, 64), 2);

    return 0;
}
