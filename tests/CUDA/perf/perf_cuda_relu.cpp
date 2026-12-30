// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_relu {

using namespace cuda_test;

extern const char layer[] = "ReLU";

static void perf_relu(const ncnn::Mat& shape, float slope)
{
    ncnn::ParamDict pd;
    pd.set(0, slope);
    perf_layer(layer, pd, {}, make_input(shape, 2.f), "slope=%.1f", slope);
}

int run()
{
    // Supplement the upstream suite with mixed signs and padded channels.
    perf_relu(ncnn::Mat(127), 0.f);
    perf_relu(ncnn::Mat(17, 19, 13), 0.f);
    perf_relu(ncnn::Mat(56, 56, 64), 0.f);
    perf_relu(ncnn::Mat(224, 224, 32), 0.f);

    if (current_precision() == Precision::int8)
        return 0;

    perf_relu(ncnn::Mat(127), 0.1f);
    perf_relu(ncnn::Mat(17, 19, 13), 0.1f);
    perf_relu(ncnn::Mat(56, 56, 64), 0.1f);
    perf_relu(ncnn::Mat(224, 224, 32), 0.1f);

    return 0;
}

} // namespace perf_cuda_relu
#endif // NCNN_CUDA
