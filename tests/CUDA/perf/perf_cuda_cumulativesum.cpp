// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_cumulativesum {

using namespace cuda_test;

extern const char layer[] = "CumulativeSum";

static void perf_cumulativesum(const ncnn::Mat& a, int axis)
{
    ncnn::ParamDict pd;
    pd.set(0, axis);

    std::vector<ncnn::Mat> weights;

    perf_layer(layer, pd, weights, a, "axis=%d", axis);
}

int run()
{
    perf_cumulativesum(make_input(ncnn::Mat(3, 2, 5, 7)), 0);
    const ncnn::Mat a4 = make_input(ncnn::Mat(32, 24, 8, 16));
    perf_cumulativesum(a4, 0);
    perf_cumulativesum(a4, 1);
    perf_cumulativesum(a4, 2);
    perf_cumulativesum(a4, 3);
    perf_cumulativesum(make_input(ncnn::Mat(256, 128)), 1);
    perf_cumulativesum(make_input(ncnn::Mat(100000)), 0);
    perf_cumulativesum(make_input(ncnn::Mat(129)), 0);
    perf_cumulativesum(make_input(ncnn::Mat(1024)), 0);
    perf_cumulativesum(make_input(ncnn::Mat(1025)), 0);
    perf_cumulativesum(make_input(ncnn::Mat(129, 128)), 1);
    return 0;
}

} // namespace perf_cuda_cumulativesum
#endif // NCNN_CUDA
