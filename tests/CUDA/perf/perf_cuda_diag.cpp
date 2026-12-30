// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_diag {

using namespace cuda_test;

extern const char layer[] = "Diag";

static void perf_diag(const ncnn::Mat& a, int diagonal)
{
    ncnn::ParamDict pd;
    pd.set(0, diagonal);
    perf_layer(layer, pd, {}, a, "diagonal=%d", diagonal);
}

int run()
{
    perf_diag(make_input(ncnn::Mat(256), 3.f), 3);
    perf_diag(make_input(ncnn::Mat(1024), 3.f), -1);
    perf_diag(make_input(ncnn::Mat(1024, 768), 3.f), 5);
    return 0;
}

} // namespace perf_cuda_diag
#endif // NCNN_CUDA
