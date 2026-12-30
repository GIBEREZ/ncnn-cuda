// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_tile {

using namespace cuda_test;

extern const char layer[] = "Tile";

static void perf_tile(const ncnn::Mat& a, int axis, int tiles)
{
    ncnn::ParamDict pd;
    pd.set(0, axis);
    pd.set(1, tiles);

    std::vector<ncnn::Mat> weights;

    perf_layer(layer, pd, weights, a, "axis=%d tiles=%d", axis, tiles);
}

int run()
{
    perf_tile(make_input(ncnn::Mat(56, 56, 64)), 0, 2);
    perf_tile(make_input(ncnn::Mat(28, 28, 128)), 1, 2);
    perf_tile(make_input(ncnn::Mat(28, 28, 32)), 2, 4);
    perf_tile(make_input(ncnn::Mat(100000)), 0, 2);

    ncnn::ParamDict pd;
    pd.set(2, IntArray(1, 2, 3));
    perf_layer(layer, pd, {}, make_input(ncnn::Mat(32, 35, 64), 127.f), "repeats=[1,2,3]");
    perf_layer(layer, pd, {}, make_input(ncnn::Mat(31, 35, 64), 127.f), "repeats=[1,2,3]");
    return 0;
}

} // namespace perf_cuda_tile
#endif // NCNN_CUDA
