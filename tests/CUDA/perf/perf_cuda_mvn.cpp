// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_mvn {

using namespace cuda_test;

extern const char layer[] = "MVN";

static void perf_mvn(const ncnn::Mat& a, int normalize, int across, float eps)
{
    ncnn::ParamDict pd;
    pd.set(0, normalize);
    pd.set(1, across);
    pd.set(2, eps);
    perf_layer(layer, pd, {}, a, "normalize=%d across=%d eps=%g", normalize, across, eps);
}

int run()
{
    perf_mvn(make_input(ncnn::Mat(56, 56, 64), 3.f), 1, 0, 0.001f);
    perf_mvn(make_input(ncnn::Mat(56, 56, 64), 3.f), 1, 1, 0.001f);
    perf_mvn(make_input(ncnn::Mat(127, 125, 31), 3.f), 0, 1, 0.0001f);
    perf_mvn(make_input(ncnn::Mat(7, 7, 512), 3.f), 1, 0, 0.001f);
    perf_mvn(make_input(ncnn::Mat(64, 32, 7, 16), 3.f), 1, 1, 0.001f);
    return 0;
}

} // namespace perf_cuda_mvn
#endif // NCNN_CUDA
