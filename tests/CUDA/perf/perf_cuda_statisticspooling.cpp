// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_statisticspooling {

using namespace cuda_test;

extern const char layer[] = "StatisticsPooling";

static void perf_statisticspooling(const ncnn::Mat& a, int stddev)
{
    ncnn::ParamDict pd;
    pd.set(0, stddev);
    perf_layer(layer, pd, {}, a, "include_stddev=%d", stddev);
}

int run()
{
    perf_statisticspooling(make_input(ncnn::Mat(56, 56, 64), 3.f), 0);
    perf_statisticspooling(make_input(ncnn::Mat(7, 7, 512), 3.f), 1);
    perf_statisticspooling(make_input(ncnn::Mat(257, 129, 8), 3.f), 1);
    perf_statisticspooling(make_input(ncnn::Mat(64, 32, 7, 16), 3.f), 1);
    perf_statisticspooling(make_input(ncnn::Mat(512, 512, 1), 1.25f), 0);
    perf_statisticspooling(make_input(ncnn::Mat(1024, 768, 3), 1.25f), 1);
    perf_statisticspooling(make_input(ncnn::Mat(511, 513, 17), 1.25f), 1);
    perf_statisticspooling(make_input(ncnn::Mat(128, 128, 64), 1.25f), 1);
    return 0;
}

} // namespace perf_cuda_statisticspooling
#endif // NCNN_CUDA
