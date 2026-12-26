// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_log {

using namespace cuda_test;

extern const char layer[] = "Log";

static void perf_log(int w, int h, float base)
{
    ncnn::ParamDict pd;
    pd.set(0, base);
    pd.set(1, 0.5f);
    pd.set(2, 1.25f);
    perf_layer(layer, pd, {}, RandomMat(w, h), "base=%g", base);
}

int run()
{
    perf_log(513, 257, -1.f);
    perf_log(1024, 512, 2.f);

    return 0;
}

} // namespace perf_cuda_log
#endif // NCNN_CUDA
