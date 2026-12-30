// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_input {

using namespace cuda_test;

extern const char layer[] = "Input";

static void perf_input(const ncnn::Mat& a)
{
    ncnn::ParamDict pd;
    pd.set(0, a.w);
    pd.set(1, a.h);
    pd.set(11, a.d);
    pd.set(2, a.c);
    perf_layer(layer, pd, {}, a, "dims=%d", a.dims);
}

int run()
{
    perf_input(make_input(ncnn::Mat(1), 3.f));
    perf_input(make_input(ncnn::Mat(56, 56, 64), 3.f));
    perf_input(make_input(ncnn::Mat(17, 19, 23, 7), 3.f));
    return 0;
}

} // namespace perf_cuda_input
#endif // NCNN_CUDA
