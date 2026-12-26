// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_deconvolution1d {

using namespace cuda_test;

extern const char layer[] = "Deconvolution1D";

static int test_cuda_deconvolution1d(const ncnn::Mat& a, int outputs, int kernel, int stride, int output_pad)
{
    const int channels = a.h;
    const int size = outputs * channels * kernel;
    ncnn::ParamDict pd;
    pd.set(0, outputs);
    pd.set(1, kernel);
    pd.set(2, 1);
    pd.set(3, stride);
    pd.set(4, kernel / 2);
    pd.set(5, 1);
    pd.set(6, size);
    pd.set(18, output_pad);

    const auto weights = make_linear_weights(size, outputs, outputs);
    return test_layer(layer, pd, weights, a, "out=%d kernel=%d stride=%d output_pad=%d",
                      outputs, kernel, stride, output_pad);
}

static int test_cuda_deconvolution1d_output_padding()
{
    return 0
           || test_cuda_deconvolution1d(RandomMat(13, 4), 4, 3, 1, 0)
           || test_cuda_deconvolution1d(RandomMat(13, 4), 4, 3, 2, 1)
           || test_cuda_deconvolution1d(RandomMat(13, 4), 8, 1, 1, 0);
}

int run()
{
    return test_cuda_deconvolution1d_output_padding();
}

} // namespace test_cuda_deconvolution1d
#endif // NCNN_CUDA
