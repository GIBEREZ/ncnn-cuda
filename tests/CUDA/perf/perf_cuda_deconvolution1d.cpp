// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_deconvolution1d {

using namespace cuda_test;

extern const char layer[] = "Deconvolution1D";

static void perf_deconvolution1d(int length, int channels, int outch, int kernel, int stride, int pad,
                                      int output_pad_right)
{
    ncnn::ParamDict pd;
    pd.set(0, outch);
    pd.set(1, kernel);
    pd.set(2, 1);
    pd.set(3, stride);
    pd.set(4, pad);
    pd.set(5, 1);
    pd.set(6, outch * channels * kernel);
    pd.set(18, output_pad_right);

    std::vector<ncnn::Mat> weights(2);
    weights[0] = make_input(ncnn::Mat(outch * channels * kernel), 0.015625f, 0.01f);
    weights[1] = make_input(ncnn::Mat(outch), 0.015625f, 0.01f, 31);

    perf_layer(layer, pd, weights, make_input(ncnn::Mat(length, channels)),
               "outch=%d k=%d s=%d p=%d output_pad_right=%d", outch, kernel, stride, pad, output_pad_right);
}

int run()
{
    perf_deconvolution1d(56, 64, 64, 3, 2, 1, 1);
    perf_deconvolution1d(28, 128, 64, 4, 2, 1, 0);
    perf_deconvolution1d(112, 32, 32, 3, 1, 1, 0);
    return 0;
}

} // namespace perf_cuda_deconvolution1d
#endif // NCNN_CUDA
