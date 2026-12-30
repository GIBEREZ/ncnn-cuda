// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_convolution3d {

using namespace cuda_test;

extern const char layer[] = "Convolution3D";

static int test_cuda_convolution3d(const ncnn::Mat& a, int outputs, int kernel, int stride)
{
    const int channels = a.c;
    const int size = outputs * channels * kernel * kernel * kernel;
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

static int test_cuda_convolution3d_padding(int pad)
{
    ncnn::ParamDict pd;
    pd.set(0, 5);
    pd.set(1, 3);
    pd.set(11, 2);
    pd.set(21, 1);
    pd.set(2, 2);
    pd.set(12, 1);
    pd.set(3, 2);
    pd.set(23, 1);
    pd.set(4, pad);
    pd.set(18, 0.125f);
    pd.set(5, 0);
    pd.set(6, 5 * 3 * 3 * 2);
    pd.set(9, 1);
    return test_layer(layer, pd, {RandomMat(pd.get(6, 0))}, RandomMat(8, 7, 3, 3),
                      "out=5 kernel=3x2x1 dilation=2x1x2 stride=2x2x1 pad=%d bias=0", pad);
}

static int test_cuda_convolution3d_kernel_stride()
{
    return 0
           || test_cuda_convolution3d(RandomMat(7, 5, 3, 4), 4, 3, 1)
           || test_cuda_convolution3d(RandomMat(7, 5, 3, 4), 4, 3, 2)
           || test_cuda_convolution3d(RandomMat(7, 5, 3, 4), 8, 1, 1);
}

int run()
{
    int ret = test_cuda_convolution3d_kernel_stride();
    ret |= test_cuda_convolution3d(RandomMat(1, 1, 1, 1), 1, 1, 1);
    ret |= test_cuda_convolution3d(RandomMat(8, 8, 4, 32), 32, 1, 1);
    ret |= test_cuda_convolution3d(RandomMat(9, 7, 5, 17), 31, 1, 1);
    // Cross the Winograd threshold with complete and partial spatial tiles.
    ret |= test_cuda_convolution3d(RandomMat(8, 8, 4, 15), 16, 3, 1);
    ret |= test_cuda_convolution3d(RandomMat(8, 8, 4, 16), 16, 3, 1);
    ret |= test_cuda_convolution3d(RandomMat(9, 7, 5, 16), 17, 3, 1);
    ret |= test_cuda_convolution3d(RandomMat(8, 8, 4, 32), 64, 3, 1);
    ret |= test_cuda_convolution3d(RandomMat(9, 7, 5, 16), 16, 3, 2);
    ret |= test_cuda_convolution3d(RandomMat(9, 7, 5, 16), 17, 3, 2);
    ret |= test_cuda_convolution3d_padding(-233);
    ret |= test_cuda_convolution3d_padding(-234);
    return ret;
}

} // namespace test_cuda_convolution3d
#endif // NCNN_CUDA
