// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_convolution {

using namespace cuda_test;

extern const char layer[] = "Convolution";

static int test_cuda_convolution(const ncnn::Mat& a, int outputs, int kernel, int stride)
{
    const int channels = a.c;
    const int size = outputs * channels * kernel * kernel;
    ncnn::ParamDict pd;
    pd.set(0, outputs);
    pd.set(1, kernel);
    pd.set(2, 1);
    pd.set(3, stride);
    pd.set(4, kernel / 2);
    pd.set(5, 1);
    pd.set(6, size);
    pd.set(8, current_precision() == Precision::int8 ? 1 : 0);

    const auto weights = make_linear_weights(size, outputs, outputs);
    return test_layer(layer, pd, weights, a, "out=%d kernel=%d stride=%d",
                      outputs, kernel, stride);
}

static int test_cuda_convolution_kernel_stride()
{
    return 0
           || test_cuda_convolution(RandomMat(7, 5, 4), 4, 3, 1)
           || test_cuda_convolution(RandomMat(7, 5, 4), 4, 3, 2)
           || test_cuda_convolution(RandomMat(7, 5, 4), 8, 1, 1);
}

int run()
{
    return test_cuda_convolution_kernel_stride();
}

} // namespace test_cuda_convolution
#endif // NCNN_CUDA
