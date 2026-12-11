// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_tile {

static void perf_tile(const ncnn::Mat& a, int axis, int tiles)
{
    ncnn::ParamDict pd;
    pd.set(0, axis);
    pd.set(1, tiles);

    std::vector<ncnn::Mat> weights;

    perf_layer("Tile", pd, weights, a, "axis=%d tiles=%d", axis, tiles);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_tile(layer_perf::make_input(ncnn::Mat(56, 56, 64)), 0, 2);
        perf_tile(layer_perf::make_input(ncnn::Mat(28, 28, 128)), 1, 2);
        perf_tile(layer_perf::make_input(ncnn::Mat(28, 28, 32)), 2, 4);
        perf_tile(layer_perf::make_input(ncnn::Mat(100000)), 0, 2);
    });
}

} // namespace perf_cuda_tile

int main()
{
    return perf_cuda_tile::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
