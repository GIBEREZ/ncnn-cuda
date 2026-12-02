// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_slice(const ncnn::Mat& input, int first, int second)
{
    ncnn::Mat slices(2);
    int* p = slices;
    p[0] = first;
    p[1] = second;

    ncnn::ParamDict pd;
    pd.set(0, slices);
    pd.set(1, 0);

    std::vector<ncnn::Mat> weights(0);
    std::vector<ncnn::Mat> inputs(1);
    inputs[0] = input;
    perf_layer("Slice", pd, weights, inputs, 2, "axis=0 split=%d+%d", first, second);
}

int main()
{
    // YOLOv8n C2f cv1 outputs at P2-P5, each split into two channel halves.
    perf_slice(PerfMat(160, 160, 128), 64, 64);
    perf_slice(PerfMat(80, 80, 256), 128, 128);
    perf_slice(PerfMat(40, 40, 512), 256, 256);
    perf_slice(PerfMat(20, 20, 1024), 512, 512);

    return 0;
}
