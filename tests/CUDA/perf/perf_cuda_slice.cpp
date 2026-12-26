// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_slice {

using namespace cuda_test;

extern const char layer[] = "Slice";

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

    perf_layer(layer, pd, weights, std::vector<ncnn::Mat>{a}, (int)slices.size(),
               "axis=%d outputs=%d", axis, (int)slices.size());
}

int run()
{
    perf_slice(make_input(ncnn::Mat(56, 56, 64)), 0, {32, 32});
    perf_slice(make_input(ncnn::Mat(56, 56, 96)), 2, {16, 20, 20});
    perf_slice(make_input(ncnn::Mat(28, 28, 32)), 2, {7, 7, 9, 5});
    perf_slice(make_input(ncnn::Mat(100000)), 0, {40000, 60000});
    return 0;
}

} // namespace perf_cuda_slice
#endif // NCNN_CUDA
