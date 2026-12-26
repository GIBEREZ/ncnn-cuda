// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_power {

using namespace cuda_test;

extern const char layer[] = "Power";

static void perf_power(const ncnn::Mat& a, float power)
{
    ncnn::ParamDict pd;
    pd.set(0, power);
    pd.set(1, 0.25f);
    pd.set(2, 1.f);
    perf_layer(layer, pd, {}, a, "power=%g", power);
}

int run()
{
    perf_power(RandomMat(57, 55, 64), 2.f);
    perf_power(RandomMat(28, 28, 128), 0.5f);

    return 0;
}

} // namespace perf_cuda_power
#endif // NCNN_CUDA
