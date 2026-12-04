// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_convolutiondepthwise1d(int w, int channels, int outch, int kernel, int dilation, int stride, int pad, int group)
{
    ncnn::ParamDict pd;
    pd.set(0, outch);
    pd.set(1, kernel);
    pd.set(2, dilation);
    pd.set(3, stride);
    pd.set(4, pad);
    pd.set(5, 1);
    pd.set(6, outch / group * channels / group * kernel * group);
    pd.set(7, group);

    std::vector<ncnn::Mat> weights(2);
    weights[0] = PerfMat(outch / group * channels / group * kernel * group);
    weights[1] = PerfMat(outch);

    perf_layer("ConvolutionDepthWise1D", pd, weights, PerfMat(w, channels),
               "out=%d k=%d d=%d s=%d p=%d g=%d", outch, kernel, dilation, stride, pad, group);
}

int main()
{
    perf_convolutiondepthwise1d(512, 64, 64, 3, 1, 1, 1, 64);
    perf_convolutiondepthwise1d(256, 128, 128, 3, 1, 1, 1, 128);
    perf_convolutiondepthwise1d(1024, 64, 64, 5, 2, 1, 4, 64);
    perf_convolutiondepthwise1d(512, 64, 128, 3, 1, 1, 1, 2);
    perf_convolutiondepthwise1d(512, 96, 192, 3, 1, 2, 1, 4);
    perf_convolutiondepthwise1d(257, 32, 32, 3, 1, 1, -233, 32);

    return 0;
}
