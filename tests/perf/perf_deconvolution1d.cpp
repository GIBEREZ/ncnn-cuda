// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_deconvolution1d(
    int w,
    int h,
    int outch,
    int kernel,
    int dilation,
    int stride,
    int pad_left,
    int pad_right,
    int output_pad_right,
    int output_w,
    int bias,
    int activation_type)
{
    ncnn::ParamDict pd;
    pd.set(0, outch);
    pd.set(1, kernel);
    pd.set(2, dilation);
    pd.set(3, stride);
    pd.set(4, pad_left);
    pd.set(5, bias);
    pd.set(6, outch * h * kernel);
    pd.set(9, activation_type);
    pd.set(15, pad_right);
    pd.set(18, output_pad_right);
    pd.set(20, output_w);

    if (activation_type == 2)
    {
        ncnn::Mat activation_params(1);
        activation_params[0] = 0.1f;
        pd.set(10, activation_params);
    }
    else if (activation_type == 3)
    {
        ncnn::Mat activation_params(2);
        activation_params[0] = -1.f;
        activation_params[1] = 2.f;
        pd.set(10, activation_params);
    }
    else if (activation_type == 6)
    {
        ncnn::Mat activation_params(2);
        activation_params[0] = 0.2f;
        activation_params[1] = 0.5f;
        pd.set(10, activation_params);
    }

    std::vector<ncnn::Mat> weights(2);
    weights[0] = PerfMat(outch * h * kernel);
    weights[1] = PerfMat(outch);

    perf_layer("Deconvolution1D", pd, weights, PerfMat(w, h),
               "out=%d k=%d d=%d s=%d p=%d,%d op=%d ow=%d bias=%d act=%d",
               outch, kernel, dilation, stride, pad_left, pad_right, output_pad_right, output_w, bias, activation_type);
}

int main()
{
    perf_deconvolution1d(512, 64, 64, 3, 1, 1, 1, 1, 0, 0, 1, 1);
    perf_deconvolution1d(256, 128, 128, 3, 1, 1, 1, 1, 0, 0, 1, 1);
    perf_deconvolution1d(128, 256, 256, 3, 1, 1, 1, 1, 0, 0, 1, 1);
    perf_deconvolution1d(64, 512, 512, 3, 1, 1, 1, 1, 0, 0, 1, 1);
    perf_deconvolution1d(512, 64, 128, 3, 1, 2, 1, 1, 1, 0, 1, 1);
    perf_deconvolution1d(512, 64, 256, 1, 1, 1, 0, 0, 0, 0, 1, 1);
    perf_deconvolution1d(1024, 32, 64, 5, 1, 1, 2, 2, 0, 0, 1, 1);
    perf_deconvolution1d(256, 256, 256, 7, 1, 2, 3, 3, 0, 0, 1, 1);
    perf_deconvolution1d(87, 32, 64, 4, 1, 2, -233, -233, 0, 174, 1, 6);
    perf_deconvolution1d(48, 64, 96, 3, 2, 2, -234, -234, 0, 94, 1, 5);

    return 0;
}
