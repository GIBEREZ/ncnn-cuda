// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_celu {

using namespace cuda_test;

extern const char layer[] = "CELU";

static void perf_celu(const ncnn::Mat& a, float alpha)
{
    ncnn::ParamDict pd;
    pd.set(0, alpha);

    std::vector<ncnn::Mat> weights;

    perf_layer(layer, pd, weights, a, "alpha=%.2f", alpha);
}

int run()
{
    perf_celu(make_input(ncnn::Mat(56, 56, 64), 1.f, -0.5f), 0.1f);
    perf_celu(make_input(ncnn::Mat(28, 28, 128), 1.f, -0.5f), 1.f);
    perf_celu(make_input(ncnn::Mat(56, 56, 64)), 0.1f);
    perf_celu(make_input(ncnn::Mat(257)), 1.f);
    perf_celu(make_input(ncnn::Mat(100000)), 1.f);
    return 0;
}

} // namespace perf_cuda_celu
#endif // NCNN_CUDA
