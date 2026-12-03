// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_deconvolutiondepthwise(
    int w,
    int h,
    int c,
    int outch,
    int kernel_w,
    int kernel_h,
    int dilation_w,
    int dilation_h,
    int stride_w,
    int stride_h,
    int pad_left,
    int pad_right,
    int pad_top,
    int pad_bottom,
    int bias,
    int group,
    int output_pad_right,
    int output_pad_bottom,
    int output_w,
    int output_h,
    int activation_type)
{
    const int weight_data_size = c / group * outch / group * kernel_w * kernel_h * group;

    ncnn::ParamDict pd;
    pd.set(0, outch);
    pd.set(1, kernel_w);
    pd.set(11, kernel_h);
    pd.set(2, dilation_w);
    pd.set(12, dilation_h);
    pd.set(3, stride_w);
    pd.set(13, stride_h);
    pd.set(4, pad_left);
    pd.set(15, pad_right);
    pd.set(14, pad_top);
    pd.set(16, pad_bottom);
    pd.set(18, output_pad_right);
    pd.set(19, output_pad_bottom);
    pd.set(20, output_w);
    pd.set(21, output_h);
    pd.set(5, bias);
    pd.set(6, weight_data_size);
    pd.set(7, group);
    pd.set(9, activation_type);

    ncnn::Mat activation_params(2);
    activation_params[0] = 0.2f;
    activation_params[1] = 0.5f;
    pd.set(10, activation_params);

    std::vector<ncnn::Mat> weights(bias ? 2 : 1);
    weights[0] = PerfMat(weight_data_size);
    if (bias)
        weights[1] = PerfMat(outch);

    perf_layer(
        "DeconvolutionDepthWise",
        pd,
        weights,
        PerfMat(w, h, c),
        "out=%d k=%dx%d d=%dx%d s=%dx%d p=%d,%d,%d,%d op=%d,%d crop=%dx%d g=%d b=%d a=%d",
        outch,
        kernel_w,
        kernel_h,
        dilation_w,
        dilation_h,
        stride_w,
        stride_h,
        pad_left,
        pad_right,
        pad_top,
        pad_bottom,
        output_pad_right,
        output_pad_bottom,
        output_w,
        output_h,
        group,
        bias,
        activation_type);
}

int main()
{
    // H3 audio VAE: 12x1 depthwise deconvolution with symmetric 15-pixel crop.
    perf_deconvolutiondepthwise(104, 1, 32, 32, 12, 1, 1, 1, 2, 1, 15, 15, 0, 0, 0, 32, 0, 0, 0, 0, 0);
    perf_deconvolutiondepthwise(207, 1, 32, 32, 12, 1, 1, 1, 2, 1, 15, 15, 0, 0, 0, 32, 0, 0, 0, 0, 0);
    perf_deconvolutiondepthwise(355, 1, 32, 32, 12, 1, 1, 1, 2, 1, 15, 15, 0, 0, 0, 32, 0, 0, 0, 0, 0);

    // General depthwise and grouped paths with bias, activation, and output padding.
    perf_deconvolutiondepthwise(15, 7, 8, 8, 3, 3, 1, 1, 2, 2, 1, 1, 1, 1, 1, 8, 0, 0, 0, 0, 1);
    perf_deconvolutiondepthwise(9, 5, 6, 9, 3, 2, 1, 1, 2, 1, 1, 0, 0, 1, 0, 3, 2, 1, 0, 0, 3);
    perf_deconvolutiondepthwise(15, 7, 4, 8, 3, 3, 1, 1, 2, 2, -234, -234, -234, -234, 1, 2, 0, 0, 7, 5, 4);

    return 0;
}
