// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_dropout {

using namespace cuda_test;

extern const char layer[] = "Dropout";

static void perf_dropout(const ncnn::Mat& a, float scale)
{
    ncnn::ParamDict pd;
    pd.set(0, scale);

    std::vector<ncnn::Mat> weights;

    perf_layer(layer, pd, weights, a, "scale=%.2f", scale);
}

int run()
{
    perf_dropout(make_input(ncnn::Mat(56, 56, 64)), 1.f);
    perf_dropout(make_input(ncnn::Mat(14, 14, 256)), 1.f);
    if (current_precision() != Precision::int8)
        perf_dropout(make_input(ncnn::Mat(56, 56, 64)), 0.5f);
    perf_dropout(make_input(ncnn::Mat(257)), 1.f);
    perf_dropout(make_input(ncnn::Mat(100000)), 1.f);
    if (current_precision() == Precision::int8)
        return 0;
    perf_dropout(make_input(ncnn::Mat(127, 125, 31)), 0.375f);
    perf_dropout(make_input(ncnn::Mat(224, 224, 64)), 0.75f);
    perf_dropout(make_input(ncnn::Mat(512, 256, 64)), 0.125f);
    return 0;
}

} // namespace perf_cuda_dropout
#endif // NCNN_CUDA
