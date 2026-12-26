// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_hardsigmoid {

using namespace cuda_test;

extern const char layer[] = "HardSigmoid";

static void perf_hardsigmoid(const ncnn::Mat& a, float alpha, float beta)
{
    ncnn::ParamDict pd;
    pd.set(0, alpha);
    pd.set(1, beta);

    std::vector<ncnn::Mat> weights;

    perf_layer(layer, pd, weights, a, "alpha=%.2f beta=%.2f", alpha, beta);
}

int run()
{
    perf_hardsigmoid(make_input(ncnn::Mat(56, 56, 64), 4.f), 0.2f, 0.5f);
    perf_hardsigmoid(make_input(ncnn::Mat(28, 28, 128), 4.f), 0.2f, 0.5f);
    perf_hardsigmoid(make_input(ncnn::Mat(56, 56, 64), 4.f), 0.1f, 0.f);
    perf_hardsigmoid(make_input(ncnn::Mat(257), 4.f), 0.2f, 0.5f);
    perf_hardsigmoid(make_input(ncnn::Mat(100000), 4.f), 0.2f, 0.5f);
    return 0;
}

} // namespace perf_cuda_hardsigmoid
#endif // NCNN_CUDA
