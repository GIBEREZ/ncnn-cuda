// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_reduction {

using namespace cuda_test;

extern const char layer[] = "Reduction";

static void perf_reduction(const ncnn::Mat& a, int op, int keepdims)
{
    ncnn::ParamDict pd;
    pd.set(0, op);
    pd.set(1, 1);
    pd.set(2, 1.f);
    pd.set(4, keepdims);
    perf_layer(layer, pd, {}, a, "op=%d keepdims=%d", op, keepdims);
}

int run()
{
    perf_reduction(RandomMat(55, 57, 64), 0, 0);
    perf_reduction(RandomMat(28, 28, 128), 4, 1);

    return 0;
}

} // namespace perf_cuda_reduction
#endif // NCNN_CUDA
