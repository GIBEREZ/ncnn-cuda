// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_threshold {

using namespace cuda_test;

extern const char layer[] = "Threshold";

static void perf_threshold(const ncnn::Mat& a, float threshold)
{
    ncnn::ParamDict pd;
    pd.set(0, threshold);
    perf_layer(layer, pd, {}, a, "threshold=%g", threshold);
}

int run()
{
    perf_threshold(make_input(ncnn::Mat(56, 56, 64), 3.f), 0.f);
    perf_threshold(make_input(ncnn::Mat(127, 125, 31), 3.f), 0.125f);
    perf_threshold(make_input(ncnn::Mat(224, 224, 64), 3.f), -0.25f);
    return 0;
}

} // namespace perf_cuda_threshold
#endif // NCNN_CUDA
