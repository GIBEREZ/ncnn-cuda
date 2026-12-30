// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_convolution {

using namespace cuda_test;

extern const char layer[] = "Convolution";

static void perf_convolution(const ncnn::Mat& a, int outputs, int kernel, int stride)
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
    perf_layer(layer, pd, weights, a, "out=%d kernel=%d stride=%d",
                      outputs, kernel, stride);
}

int run()
{
    perf_convolution(RandomMat(55, 57, 32), 32, 3, 1);
    perf_convolution(RandomMat(28, 28, 64), 64, 3, 2);

    // The original adapter supplies floating weights only. Run the same
    // geometries with signed kernels and a scale per output channel.
    if (current_precision() == Precision::int8)
    {
        perf_convolution(RandomMat(224, 224, 3), 64, 7, 2);
        perf_convolution(RandomMat(56, 56, 64), 64, 3, 1);
        perf_convolution(RandomMat(28, 28, 128), 128, 3, 1);
        perf_convolution(RandomMat(14, 14, 256), 256, 3, 1);
        perf_convolution(RandomMat(7, 7, 512), 512, 3, 1);
        perf_convolution(RandomMat(56, 56, 64), 128, 3, 2);
        perf_convolution(RandomMat(56, 56, 64), 256, 1, 1);
    }

    return 0;
}

} // namespace perf_cuda_convolution
#endif // NCNN_CUDA
