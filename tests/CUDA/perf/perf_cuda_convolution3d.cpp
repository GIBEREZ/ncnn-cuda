// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_convolution3d {

using namespace cuda_test;

extern const char layer[] = "Convolution3D";

static void perf_convolution3d(const ncnn::Mat& a, int outputs, int kernel, int stride)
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
    perf_layer(layer, pd, weights, a, "out=%d kernel=%d stride=%d",
                      outputs, kernel, stride);
}

int run()
{
    perf_convolution3d(RandomMat(17, 15, 7, 8), 16, 3, 1);
    perf_convolution3d(RandomMat(24, 24, 8, 16), 16, 3, 2);

    return 0;
}

} // namespace perf_cuda_convolution3d
#endif // NCNN_CUDA
