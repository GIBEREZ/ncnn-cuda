// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_memorydata {

using namespace cuda_test;

extern const char layer[] = "MemoryData";

static int test_cuda_memorydata(int width, int height, int channels)
{
    const bool bytes = current_precision() == Precision::int8;
    ncnn::ParamDict pd;
    pd.set(0, width);
    pd.set(1, height);
    pd.set(2, channels);
    pd.set(21, bytes ? 3 : 1);
    ncnn::Mat data = make_input(ncnn::Mat(width, height, channels), 64.f);
    if (bytes) data = encode(data, Precision::int8);
    return test_layer(layer, pd, {data}, std::vector<ncnn::Mat>(), 1, "model=%dx%dx%d", width, height, channels);
}

static int test_cuda_memorydata_model()
{
    return 0
           || test_cuda_memorydata(1, 1, 1)
           || test_cuda_memorydata(7, 3, 5)
           || test_cuda_memorydata(16, 8, 4);
}

int run()
{
    return test_cuda_memorydata_model();
}

} // namespace test_cuda_memorydata
#endif // NCNN_CUDA
