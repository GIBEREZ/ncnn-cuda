// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_deconvolutiondepthwise {

using namespace cuda_test;

extern const char layer[] = "DeconvolutionDepthWise";

static void perf_deconvolutiondepthwise(int w, int h, int channels, int outch, int kernel, int stride, int pad,
                                             int group, int output_pad_right, int output_pad_bottom)
{
    ncnn::ParamDict pd;
    pd.set(0, outch);
    pd.set(1, kernel);
    pd.set(2, 1);
    pd.set(3, stride);
    pd.set(4, pad);
    pd.set(5, 1);
    pd.set(6, outch / group * channels / group * kernel * kernel * group);
    pd.set(7, group);
    pd.set(18, output_pad_right);
    pd.set(19, output_pad_bottom);

    std::vector<ncnn::Mat> weights(2);
    weights[0] = make_input(ncnn::Mat(outch / group * channels / group * kernel * kernel * group), 0.015625f, 0.01f);
    weights[1] = make_input(ncnn::Mat(outch), 0.015625f, 0.01f, 31);

    perf_layer(layer, pd, weights, make_input(ncnn::Mat(w, h, channels)),
               "outch=%d k=%d s=%d p=%d group=%d output_pad=%d,%d",
               outch, kernel, stride, pad, group, output_pad_right, output_pad_bottom);
}

int run()
{
    perf_deconvolutiondepthwise(56, 56, 64, 64, 3, 2, 1, 64, 1, 1);
    perf_deconvolutiondepthwise(28, 28, 128, 128, 4, 2, 1, 128, 0, 0);
    perf_deconvolutiondepthwise(56, 56, 64, 64, 3, 1, 1, 2, 0, 0);
    return 0;
}

} // namespace perf_cuda_deconvolutiondepthwise
#endif // NCNN_CUDA
