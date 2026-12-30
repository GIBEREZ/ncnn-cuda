// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_convolutiondepthwise {

using namespace cuda_test;

extern const char layer[] = "ConvolutionDepthWise";

static void perf_convolutiondepthwise(const ncnn::Mat& a, int outputs, int kernel, int stride, int groups)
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
    perf_layer(layer, pd, weights, a, "out=%d kernel=%d stride=%d groups=%d",
                      outputs, kernel, stride, groups);
}

int run()
{
    perf_convolutiondepthwise(RandomMat(55, 57, 32), 32, 3, 1, 32);
    perf_convolutiondepthwise(RandomMat(28, 28, 64), 64, 3, 2, 64);

    // Match the original floating geometries using one INT8 scale per group.
    if (current_precision() == Precision::int8)
    {
        perf_convolutiondepthwise(RandomMat(112, 112, 32), 32, 3, 1, 32);
        perf_convolutiondepthwise(RandomMat(56, 56, 64), 64, 3, 1, 64);
        perf_convolutiondepthwise(RandomMat(28, 28, 128), 128, 3, 1, 128);
        perf_convolutiondepthwise(RandomMat(14, 14, 256), 256, 3, 1, 256);
        perf_convolutiondepthwise(RandomMat(7, 7, 512), 512, 3, 1, 512);
        perf_convolutiondepthwise(RandomMat(56, 56, 64), 64, 5, 1, 64);
    }

    return 0;
}

} // namespace perf_cuda_convolutiondepthwise
#endif // NCNN_CUDA
