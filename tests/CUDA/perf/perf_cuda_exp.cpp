// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_exp {

using namespace cuda_test;

extern const char layer[] = "Exp";

static void perf_exp(const ncnn::Mat& a, float base, float scale, float shift)
{
    ncnn::ParamDict pd;
    pd.set(0, base);
    pd.set(1, scale);
    pd.set(2, shift);

    std::vector<ncnn::Mat> weights;

    perf_layer(layer, pd, weights, a, "base=%.1f scale=%.1f shift=%.1f", base, scale, shift);
}

int run()
{
    perf_exp(make_input(ncnn::Mat(56, 56, 64)), -1.f, 1.f, 0.f);
    perf_exp(make_input(ncnn::Mat(28, 28, 128)), -1.f, 1.f, 0.f);
    perf_exp(make_input(ncnn::Mat(56, 56, 64)), 2.f, 0.5f, -1.f);
    perf_exp(make_input(ncnn::Mat(257)), -1.f, 1.f, 0.f);
    perf_exp(make_input(ncnn::Mat(100000)), -1.f, 1.f, 0.f);
    return 0;
}

} // namespace perf_cuda_exp
#endif // NCNN_CUDA
