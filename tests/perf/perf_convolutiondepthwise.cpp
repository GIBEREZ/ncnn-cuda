// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_convolutiondepthwise(int w, int h, int c, int kernel, int dilation, int stride, int pad, int group, int activation_type = 0)
{
    ncnn::ParamDict pd;
    pd.set(0, c);
    pd.set(1, kernel);
    pd.set(2, dilation);
    pd.set(3, stride);
    pd.set(4, pad);
    pd.set(5, 1);
    pd.set(6, c * kernel * kernel);
    pd.set(7, group);

    pd.set(9, activation_type);
    if (activation_type == 2)
    {
        ncnn::Mat params(1);
        params[0] = 0.1f;
        pd.set(10, params);
    }

    std::vector<ncnn::Mat> weights(2);
    weights[0] = PerfMat(c * kernel * kernel);
    weights[1] = PerfMat(c);

    perf_layer("ConvolutionDepthWise", pd, weights, PerfMat(w, h, c),
               "k=%d s=%d g=%d act=%d", kernel, stride, group, activation_type);
}

int main()
{
    perf_convolutiondepthwise(112, 112, 32, 3, 1, 1, 1, 32);
    perf_convolutiondepthwise(56, 56, 64, 3, 1, 1, 1, 64);
    perf_convolutiondepthwise(28, 28, 128, 3, 1, 1, 1, 128);
    perf_convolutiondepthwise(14, 14, 256, 3, 1, 1, 1, 256);
    perf_convolutiondepthwise(7, 7, 512, 3, 1, 1, 1, 512);
    perf_convolutiondepthwise(56, 56, 64, 5, 1, 1, 2, 64);

    // Distinct depthwise geometries in NanoDet-m with a 320x320 input.
    perf_convolutiondepthwise(80, 80, 24, 3, 1, 2, 1, 24);
    perf_convolutiondepthwise(80, 80, 58, 3, 1, 2, 1, 58);
    perf_convolutiondepthwise(40, 40, 58, 3, 1, 1, 1, 58);
    perf_convolutiondepthwise(40, 40, 116, 3, 1, 2, 1, 116);
    perf_convolutiondepthwise(20, 20, 116, 3, 1, 1, 1, 116);
    perf_convolutiondepthwise(20, 20, 232, 3, 1, 2, 1, 232);
    perf_convolutiondepthwise(10, 10, 232, 3, 1, 1, 1, 232);
    perf_convolutiondepthwise(40, 40, 96, 3, 1, 1, 1, 96, 2);
    perf_convolutiondepthwise(20, 20, 96, 3, 1, 1, 1, 96, 2);
    perf_convolutiondepthwise(10, 10, 96, 3, 1, 1, 1, 96, 2);

    return 0;
}
