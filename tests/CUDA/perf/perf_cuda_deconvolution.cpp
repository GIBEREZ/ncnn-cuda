// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_deconvolution {

using namespace cuda_test;

extern const char layer[] = "Deconvolution";

static void perf_deconvolution(const ncnn::Mat& a, int outputs, int kernel, int stride, int output_pad)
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
    pd.set(18, output_pad);

    const auto weights = make_linear_weights(size, outputs, outputs);
    perf_layer(layer, pd, weights, a, "out=%d kernel=%d stride=%d output_pad=%d",
                      outputs, kernel, stride, output_pad);
}

int run()
{
    perf_deconvolution(RandomMat(55, 57, 32), 32, 3, 1, 0);
    perf_deconvolution(RandomMat(28, 28, 64), 64, 3, 2, 1);

    return 0;
}

} // namespace perf_cuda_deconvolution
#endif // NCNN_CUDA
