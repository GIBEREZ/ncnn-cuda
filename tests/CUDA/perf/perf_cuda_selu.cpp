// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_selu {

using namespace cuda_test;

extern const char layer[] = "SELU";

static void perf_selu(const ncnn::Mat& a, float alpha, float lambda)
{
    ncnn::ParamDict pd;
    pd.set(0, alpha);
    pd.set(1, lambda);

    std::vector<ncnn::Mat> weights;

    perf_layer(layer, pd, weights, a, "alpha=%.6f lambda=%.6f", alpha, lambda);
}

int run()
{
    perf_selu(make_input(ncnn::Mat(56, 56, 64)), 1.67326324f, 1.05070099f);
    perf_selu(make_input(ncnn::Mat(28, 28, 128)), 1.67326324f, 1.05070099f);
    perf_selu(make_input(ncnn::Mat(257)), 1.67326324f, 1.05070099f);
    perf_selu(make_input(ncnn::Mat(100000)), 1.67326324f, 1.05070099f);
    return 0;
}

} // namespace perf_cuda_selu
#endif // NCNN_CUDA
