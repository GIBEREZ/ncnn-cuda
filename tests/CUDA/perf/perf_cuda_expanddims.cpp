// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_expanddims {

using namespace cuda_test;

extern const char layer[] = "ExpandDims";

static void perf_expanddims(const ncnn::Mat& a, const ncnn::Mat& axes)
{
    ncnn::ParamDict pd;
    pd.set(3, axes);
    perf_layer(layer, pd, {}, a, "axes=%d first=%d", axes.w, ((const int*)axes)[0]);
}

int run()
{
    perf_expanddims(make_input(ncnn::Mat(1024, 128), 3.f), IntArray(1));
    perf_expanddims(make_input(ncnn::Mat(513, 1024), 3.f), IntArray(1));
    perf_expanddims(make_input(ncnn::Mat(63, 63, 16), 3.f), IntArray(0));
    return 0;
}

} // namespace perf_cuda_expanddims
#endif // NCNN_CUDA
