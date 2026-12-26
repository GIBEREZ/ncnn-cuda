// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_softmax {

using namespace cuda_test;

extern const char layer[] = "Softmax";

static void perf_softmax(const ncnn::Mat& a, int axis)
{
    ncnn::ParamDict pd;
    pd.set(0, axis);
    pd.set(1, 1);
    perf_layer(layer, pd, {}, a, "axis=%d", axis);
}

int run()
{
    perf_softmax(RandomMat(2048, 128), 1);
    perf_softmax(RandomMat(57, 55, 64), 0);

    return 0;
}

} // namespace perf_cuda_softmax
#endif // NCNN_CUDA
