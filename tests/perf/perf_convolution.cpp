// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_convolution(int w, int h, int c, int outch, int kernel, int dilation, int stride, int pad, int activation = 0)
{
    ncnn::ParamDict pd;
    pd.set(0, outch);
    pd.set(1, kernel);
    pd.set(2, dilation);
    pd.set(3, stride);
    pd.set(4, pad);
    pd.set(5, 1);
    pd.set(6, outch * c * kernel * kernel);

    pd.set(9, activation);
    if (activation == 2)
    {
        ncnn::Mat slope(1);
        slope[0] = 0.1f;
        pd.set(10, slope);
    }

    std::vector<ncnn::Mat> weights(2);
    weights[0] = PerfMat(outch * c * kernel * kernel);
    weights[1] = PerfMat(outch);

    perf_layer("Convolution", pd, weights, PerfMat(w, h, c),
               "out=%d k=%d d=%d s=%d p=%d act=%d", outch, kernel, dilation, stride, pad, activation);
}

int main()
{
    // Generic convolution geometries retained from the original suite.
    perf_convolution(224, 224, 3, 64, 7, 1, 2, 3);
    perf_convolution(56, 56, 64, 64, 3, 1, 1, 1);
    perf_convolution(28, 28, 128, 128, 3, 1, 1, 1);
    perf_convolution(14, 14, 256, 256, 3, 1, 1, 1);
    perf_convolution(7, 7, 512, 512, 3, 1, 1, 1);
    perf_convolution(56, 56, 64, 128, 3, 1, 2, 1);
    perf_convolution(56, 56, 64, 256, 1, 1, 1, 0);

    // YOLOv8n FP32 batch=1 paths, from the 640 input down to the detection heads.
    perf_convolution(640, 640, 3, 16, 3, 1, 2, 1);
    perf_convolution(320, 320, 16, 32, 3, 1, 2, 1);
    perf_convolution(160, 160, 32, 64, 3, 1, 2, 1);
    perf_convolution(80, 80, 64, 128, 3, 1, 2, 1);
    perf_convolution(40, 40, 128, 256, 3, 1, 2, 1);

    perf_convolution(160, 160, 64, 64, 3, 1, 1, 1);
    perf_convolution(80, 80, 64, 64, 3, 1, 1, 1);
    perf_convolution(40, 40, 128, 64, 3, 1, 1, 1);
    perf_convolution(20, 20, 256, 64, 3, 1, 1, 1);

    perf_convolution(80, 80, 64, 64, 1, 1, 1, 0);
    perf_convolution(40, 40, 128, 64, 1, 1, 1, 0);
    perf_convolution(20, 20, 256, 64, 1, 1, 1, 0);

    // ResNet18 FP32 convolutions grouped by input shape and fused activation.
    perf_convolution(224, 224, 3, 64, 7, 1, 2, 3, 1);
    perf_convolution(56, 56, 64, 64, 1, 1, 1, 0, 0);
    perf_convolution(56, 56, 64, 64, 3, 1, 1, 1, 1);
    perf_convolution(56, 56, 64, 128, 1, 1, 2, 0, 0);
    perf_convolution(56, 56, 64, 128, 3, 1, 2, 1, 1);
    perf_convolution(28, 28, 128, 128, 3, 1, 1, 1, 1);
    perf_convolution(28, 28, 128, 256, 1, 1, 2, 0, 0);
    perf_convolution(28, 28, 128, 256, 3, 1, 2, 1, 1);
    perf_convolution(14, 14, 256, 256, 3, 1, 1, 1, 1);
    perf_convolution(14, 14, 256, 512, 1, 1, 2, 0, 0);
    perf_convolution(14, 14, 256, 512, 3, 1, 2, 1, 1);
    perf_convolution(7, 7, 512, 512, 3, 1, 1, 1, 1);

    // NanoDet-m FP32 convolutions grouped by input shape and fused activation.
    perf_convolution(320, 320, 3, 24, 3, 1, 2, 1, 2);
    perf_convolution(40, 40, 24, 58, 1, 1, 1, 0, 2);
    perf_convolution(80, 80, 24, 58, 1, 1, 1, 0, 2);
    perf_convolution(40, 40, 58, 58, 1, 1, 1, 0, 2);
    perf_convolution(20, 20, 116, 116, 1, 1, 1, 0, 2);
    perf_convolution(40, 40, 116, 116, 1, 1, 1, 0, 2);
    perf_convolution(10, 10, 232, 232, 1, 1, 1, 0, 2);
    perf_convolution(20, 20, 232, 232, 1, 1, 1, 0, 2);
    perf_convolution(40, 40, 116, 96, 1, 1, 1, 0, 0);
    perf_convolution(20, 20, 232, 96, 1, 1, 1, 0, 0);
    perf_convolution(10, 10, 464, 96, 1, 1, 1, 0, 0);
    perf_convolution(40, 40, 96, 96, 1, 1, 1, 0, 2);
    perf_convolution(40, 40, 96, 112, 1, 1, 1, 0, 0);
    perf_convolution(20, 20, 96, 96, 1, 1, 1, 0, 2);
    perf_convolution(20, 20, 96, 112, 1, 1, 1, 0, 0);
    perf_convolution(10, 10, 96, 96, 1, 1, 1, 0, 2);
    perf_convolution(10, 10, 96, 112, 1, 1, 1, 0, 0);

    return 0;
}
