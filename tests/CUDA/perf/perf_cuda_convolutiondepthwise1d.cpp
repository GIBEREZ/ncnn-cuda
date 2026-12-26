// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_convolutiondepthwise1d {

using namespace cuda_test;

extern const char layer[] = "ConvolutionDepthWise1D";

static void perf_convolutiondepthwise1d(int length, int channels, int outch, int kernel, int stride, int pad,
                                             int dilation, int group)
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
    weights[0] = make_input(ncnn::Mat(outch / group * channels / group * kernel * group), 0.015625f, 0.01f);
    weights[1] = make_input(ncnn::Mat(outch), 0.015625f, 0.01f, 31);

    perf_layer(layer, pd, weights, make_input(ncnn::Mat(length, channels)),
               "outch=%d k=%d s=%d p=%d d=%d group=%d", outch, kernel, stride, pad, dilation, group);
}

int run()
{
    perf_convolutiondepthwise1d(56, 64, 64, 3, 1, 1, 1, 64);
    perf_convolutiondepthwise1d(56, 128, 128, 3, 2, 1, 1, 128);
    perf_convolutiondepthwise1d(112, 64, 64, 5, 1, 2, 1, 2);
    return 0;
}

} // namespace perf_cuda_convolutiondepthwise1d
#endif // NCNN_CUDA
