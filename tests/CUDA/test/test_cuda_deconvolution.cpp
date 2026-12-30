// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_deconvolution {

using namespace cuda_test;

extern const char layer[] = "Deconvolution";

static int test_cuda_deconvolution(const ncnn::Mat& a, int outputs, int kernel, int stride, int output_pad, int pad = -1, int dilation = 1)
{
    const int channels = a.c;
    const int size = outputs * channels * kernel * kernel;
    ncnn::ParamDict pd;
    pd.set(0, outputs);
    pd.set(1, kernel);
    pd.set(2, dilation);
    pd.set(3, stride);
    pd.set(4, pad < 0 ? kernel / 2 : pad);
    pd.set(5, 1);
    pd.set(6, size);
    pd.set(18, output_pad);

    const auto weights = make_linear_weights(size, outputs, outputs);
    return test_layer(layer, pd, weights, a, "out=%d kernel=%d stride=%d output_pad=%d pad=%d dilation=%d",
                      outputs, kernel, stride, output_pad, pd.get(4, 0), dilation);
}

static int test_cuda_deconvolution_dynamic(int pad, bool bias)
{
    ncnn::ParamDict pd;
    pd.set(28, 1);
    pd.set(2, 2);
    pd.set(12, 1);
    pd.set(3, 2);
    pd.set(13, 1);
    pd.set(4, pad);
    pd.set(5, (int)bias);
    pd.set(9, 1);
    pd.set(18, 1);
    pd.set(19, 0);
    pd.set(20, 11);
    pd.set(21, 4);

    // Each filter channel has 3 * 3 * 6 coefficients, excluding padding.
    std::vector<ncnn::Mat> inputs = {RandomMat(5, 5, 3), RandomMat(3, 3, 6, 3)};
    if (bias)
        inputs.push_back(RandomMat(3, 1, 2));
    return test_layer(layer, pd, {}, inputs, 1, "dynamic=1 pad=%d bias=%d out=11x4", pad, (int)bias);
}

static int test_cuda_deconvolution_output_padding()
{
    return 0
           || test_cuda_deconvolution(RandomMat(7, 5, 4), 4, 3, 1, 0)
           || test_cuda_deconvolution(RandomMat(7, 5, 4), 4, 3, 2, 1)
           || test_cuda_deconvolution(RandomMat(7, 5, 4), 8, 1, 1, 0);
}

int run()
{
    int ret = test_cuda_deconvolution_output_padding();
    ret |= test_cuda_deconvolution(RandomMat(1, 1, 1), 1, 1, 1, 0);
    ret |= test_cuda_deconvolution(RandomMat(7, 5, 16), 9, 2, 2, 0, 0);
    ret |= test_cuda_deconvolution(RandomMat(9, 7, 17), 13, 3, 1, 0, 2, 2);
    ret |= test_cuda_deconvolution(RandomMat(11, 7, 32), 16, 3, 2, 1, 1);
    // Exercise both compact projection tiles and the transition to the larger grid.
    ret |= test_cuda_deconvolution(RandomMat(4, 4, 512), 512, 4, 2, 0, 1);
    ret |= test_cuda_deconvolution(RandomMat(6, 3, 32), 32, 4, 2, 0, 1);
    ret |= test_cuda_deconvolution(RandomMat(8, 4, 64), 32, 4, 2, 0, 1);
    ret |= test_cuda_deconvolution(RandomMat(7, 5, 64), 32, 4, 2, 0, 1);
    ret |= test_cuda_deconvolution(RandomMat(8, 8, 32), 32, 4, 2, 0, 1);
    ret |= test_cuda_deconvolution(RandomMat(13, 5, 32), 32, 4, 2, 0, 1);
    ret |= test_cuda_deconvolution(RandomMat(9, 9, 65), 16, 4, 2, 0, 1);
    ret |= test_cuda_deconvolution_dynamic(-233, true);
    ret |= test_cuda_deconvolution_dynamic(-234, false);
    return ret;
}

} // namespace test_cuda_deconvolution
#endif // NCNN_CUDA
