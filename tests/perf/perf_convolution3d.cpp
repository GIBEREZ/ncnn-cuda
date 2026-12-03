// Copyright 2026 Futz12 <pchar.cn>
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_convolution3d(int w, int h, int d, int c, int outch, int kernel, int dilation, int stride, int pad)
{
    ncnn::ParamDict pd;
    pd.set(0, outch);    // num_output
    pd.set(1, kernel);   // kernel_w
    pd.set(2, dilation); // dilation_w
    pd.set(3, stride);   // stride_w
    pd.set(4, pad);      // pad_w
    pd.set(5, 1);        // bias_term
    pd.set(6, outch * c * kernel * kernel * kernel);

    std::vector<ncnn::Mat> weights(2);
    weights[0] = PerfMat(outch * c * kernel * kernel * kernel);
    weights[1] = PerfMat(outch);

    perf_layer("Convolution3D", pd, weights, PerfMat(w, h, d, c),
               "out=%d k=%d d=%d s=%d p=%d", outch, kernel, dilation, stride, pad);
}

static void perf_convolution3d_axis(int w, int h, int d, int c, int outch,
                                    int kernel_w, int kernel_h, int kernel_d,
                                    int dilation_w, int dilation_h, int dilation_d,
                                    int stride_w, int stride_h, int stride_d,
                                    int pad_left, int pad_right, int pad_top, int pad_bottom, int pad_front, int pad_behind)
{
    ncnn::ParamDict pd;
    pd.set(0, outch);
    pd.set(1, kernel_w);
    pd.set(11, kernel_h);
    pd.set(21, kernel_d);
    pd.set(2, dilation_w);
    pd.set(12, dilation_h);
    pd.set(22, dilation_d);
    pd.set(3, stride_w);
    pd.set(13, stride_h);
    pd.set(23, stride_d);
    pd.set(4, pad_left);
    pd.set(15, pad_right);
    pd.set(14, pad_top);
    pd.set(16, pad_bottom);
    pd.set(24, pad_front);
    pd.set(17, pad_behind);
    pd.set(18, 0.f);
    pd.set(5, 1);
    pd.set(6, outch * c * kernel_w * kernel_h * kernel_d);

    std::vector<ncnn::Mat> weights(2);
    weights[0] = PerfMat(outch * c * kernel_w * kernel_h * kernel_d);
    weights[1] = PerfMat(outch);

    perf_layer("Convolution3D", pd, weights, PerfMat(w, h, d, c),
               "out=%d k=%dx%dx%d dil=%dx%dx%d s=%dx%dx%d p=%d,%d,%d,%d,%d,%d",
               outch,
               kernel_w, kernel_h, kernel_d,
               dilation_w, dilation_h, dilation_d,
               stride_w, stride_h, stride_d,
               pad_left, pad_right, pad_top, pad_bottom, pad_front, pad_behind);
}

int main()
{
    // direct convolution
    perf_convolution3d(24, 24, 16, 4, 16, 3, 1, 1, 1);
    perf_convolution3d(16, 16, 16, 8, 16, 3, 1, 2, 1);

    // winograd222 (3x3x3 stride 1)
    perf_convolution3d(16, 16, 16, 16, 16, 3, 1, 1, 1);
    perf_convolution3d(16, 16, 16, 32, 32, 3, 1, 1, 1);
    perf_convolution3d(12, 12, 12, 64, 64, 3, 1, 1, 1);

    // gemm (3x3x3 stride 2)
    perf_convolution3d(16, 16, 16, 32, 64, 3, 1, 2, 1);
    perf_convolution3d(12, 12, 12, 64, 64, 3, 1, 2, 1);

    // 1x1x1
    perf_convolution3d(16, 16, 16, 64, 64, 1, 1, 1, 0);
    perf_convolution3d(12, 12, 12, 128, 128, 1, 1, 1, 0);

    // H3 spatial and temporal VAE encoder parameter families.
    perf_convolution3d_axis(24, 24, 1, 32, 32,
                            3, 3, 1, 1, 1, 1, 2, 2, 1,
                            0, 0, 0, 0, 0, 0);
    perf_convolution3d_axis(16, 16, 16, 32, 32,
                            3, 3, 3, 1, 1, 1, 2, 2, 2,
                            0, 0, 0, 0, 0, 0);
    perf_convolution3d_axis(16, 16, 16, 32, 32,
                            3, 3, 3, 1, 1, 1, 2, 2, 1,
                            0, 0, 0, 0, 0, 0);

    // Generic non-H3 coverage with independently varying axes.
    perf_convolution3d_axis(13, 11, 9, 8, 8,
                            2, 3, 2, 1, 2, 1, 2, 1, 1,
                            1, 1, 1, 1, 0, 1);

    return 0;
}
