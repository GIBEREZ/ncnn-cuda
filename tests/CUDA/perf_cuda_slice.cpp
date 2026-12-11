// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_slice {


static ncnn::Mat make_slices(std::initializer_list<int> values)
{
    ncnn::Mat slices((int)values.size());
    int* ptr = slices;
    int index = 0;
    for (int value : values)
        ptr[index++] = value;
    return slices;
}

static void perf_slice(const ncnn::Mat& a, int axis, std::initializer_list<int> slices)
{
    ncnn::ParamDict pd;
    pd.set(0, make_slices(slices));
    pd.set(1, axis);

    std::vector<ncnn::Mat> weights;

    perf_layer("Slice", pd, weights, std::vector<ncnn::Mat>{a}, (int)slices.size(),
               "axis=%d outputs=%d", axis, (int)slices.size());
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_slice(layer_perf::make_input(ncnn::Mat(56, 56, 64)), 0, {32, 32});
        perf_slice(layer_perf::make_input(ncnn::Mat(56, 56, 96)), 2, {16, 20, 20});
        perf_slice(layer_perf::make_input(ncnn::Mat(28, 28, 32)), 2, {7, 7, 9, 5});
        perf_slice(layer_perf::make_input(ncnn::Mat(100000)), 0, {40000, 60000});
    });
}

} // namespace perf_cuda_slice

int main()
{
    return perf_cuda_slice::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
