// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_convolution1d {

using namespace cuda_test;

extern const char layer[] = "Convolution1D";

static int test_cuda_convolution1d(const ncnn::Mat& a, int outputs, int kernel, int stride)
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

    const auto weights = make_linear_weights(size, outputs, outputs);
    return test_layer(layer, pd, weights, a, "out=%d kernel=%d stride=%d",
                      outputs, kernel, stride);
}

static int test_cuda_convolution1d_dynamic(int pad, bool bias)
{
    ncnn::ParamDict pd;
    pd.set(19, 1);
    pd.set(2, 2);
    pd.set(3, 2);
    pd.set(4, pad);
    pd.set(5, (int)bias);
    pd.set(18, 0.25f);
    pd.set(9, 2);
    ncnn::Mat slope(1);
    slope[0] = 0.125f;
    pd.set(10, slope);

    // Neither the weight nor the bias has a tightly packed channel pitch.
    std::vector<ncnn::Mat> inputs = {RandomMat(18, 5), RandomMat(3, 5, 6)};
    if (bias)
        inputs.push_back(RandomMat(3, 1, 2));
    return test_layer(layer, pd, {}, inputs, 1, "dynamic=1 pad=%d bias=%d dilation=2 stride=2", pad, (int)bias);
}

static int test_cuda_convolution1d_kernel_stride()
{
    return 0
           || test_cuda_convolution1d(RandomMat(13, 4), 4, 3, 1)
           || test_cuda_convolution1d(RandomMat(13, 4), 4, 3, 2)
           || test_cuda_convolution1d(RandomMat(13, 4), 8, 1, 1);
}

int run()
{
    int ret = test_cuda_convolution1d_kernel_stride();
    ret |= test_cuda_convolution1d(RandomMat(1, 1), 1, 1, 1);
    // Cross the small direct limit, then exercise full windows and scalar tails.
    ret |= test_cuda_convolution1d(RandomMat(64, 32), 64, 1, 1);
    ret |= test_cuda_convolution1d(RandomMat(65, 32), 64, 1, 1);
    ret |= test_cuda_convolution1d(RandomMat(96, 32), 64, 1, 1);
    ret |= test_cuda_convolution1d(RandomMat(97, 17), 33, 3, 1);
    ret |= test_cuda_convolution1d(RandomMat(128, 32), 32, 3, 2);
    ret |= test_cuda_convolution1d(RandomMat(129, 32), 32, 5, 1);
    ret |= test_cuda_convolution1d(RandomMat(64, 256), 32, 3, 1);
    ret |= test_cuda_convolution1d(RandomMat(128, 112), 32, 7, 2);
    ret |= test_cuda_convolution1d(RandomMat(101, 32), 24, 4, 2);
    ret |= test_cuda_convolution1d_dynamic(-233, true);
    ret |= test_cuda_convolution1d_dynamic(-234, false);
    return ret;
}

} // namespace test_cuda_convolution1d
#endif // NCNN_CUDA
