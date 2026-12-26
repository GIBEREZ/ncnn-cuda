// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_clip {

using namespace cuda_test;

extern const char layer[] = "Clip";

static void perf_clip(const ncnn::Mat& a, float min_value, float max_value)
{
    ncnn::ParamDict pd;
    pd.set(0, min_value);
    pd.set(1, max_value);

    std::vector<ncnn::Mat> weights;

    perf_layer(layer, pd, weights, a, "min=%.2f max=%.2f", min_value, max_value);
}

int run()
{
    perf_clip(make_input(ncnn::Mat(56, 56, 64), 4.f, -0.5f), -0.25f, 0.25f);
    perf_clip(make_input(ncnn::Mat(28, 28, 128), 4.f, 0.5f), -0.25f, 0.25f);
    perf_clip(make_input(ncnn::Mat(14, 14, 256), 4.f), -0.5f, 0.75f);
    perf_clip(make_input(ncnn::Mat(257), 4.f, -0.5f), -0.25f, 0.25f);
    perf_clip(make_input(ncnn::Mat(100000), 4.f, -0.5f), -0.25f, 0.25f);
    return 0;
}

} // namespace perf_cuda_clip
#endif // NCNN_CUDA
