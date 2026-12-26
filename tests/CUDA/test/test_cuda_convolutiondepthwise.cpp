// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_convolutiondepthwise {

using namespace cuda_test;

extern const char layer[] = "ConvolutionDepthWise";

static int test_cuda_convolutiondepthwise(const ncnn::Mat& a, int outputs, int kernel, int stride, int groups)
{
    const int channels = a.c;
    const int size = outputs * channels / groups * kernel * kernel;
    ncnn::ParamDict pd;
    pd.set(0, outputs);
    pd.set(1, kernel);
    pd.set(2, 1);
    pd.set(3, stride);
    pd.set(4, kernel / 2);
    pd.set(5, 1);
    pd.set(6, size);
    pd.set(7, groups);
    pd.set(8, current_precision() == Precision::int8 ? 1 : 0);

    const auto weights = make_linear_weights(size, outputs, groups);
    return test_layer(layer, pd, weights, a, "out=%d kernel=%d stride=%d groups=%d",
                      outputs, kernel, stride, groups);
}

static int test_cuda_convolutiondepthwise_groups()
{
    return 0
           || test_cuda_convolutiondepthwise(RandomMat(7, 5, 4), 4, 3, 1, 4)
           || test_cuda_convolutiondepthwise(RandomMat(7, 5, 4), 4, 3, 2, 2)
           || test_cuda_convolutiondepthwise(RandomMat(7, 5, 4), 8, 1, 1, 2);
}

int run()
{
    return test_cuda_convolutiondepthwise_groups();
}

} // namespace test_cuda_convolutiondepthwise
#endif // NCNN_CUDA
