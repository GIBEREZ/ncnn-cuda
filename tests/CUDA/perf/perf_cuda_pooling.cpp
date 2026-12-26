// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_pooling {

using namespace cuda_test;

extern const char layer[] = "Pooling";

static void perf_pooling(const ncnn::Mat& a, int type, int global)
{
    ncnn::ParamDict pd;
    pd.set(0, type);
    pd.set(1, 3);
    pd.set(2, 2);
    pd.set(3, 1);
    pd.set(4, global);
    pd.set(5, 0);
    pd.set(6, 1);
    perf_layer(layer, pd, {}, a, "type=%d global=%d", type, global);
}

int run()
{
    perf_pooling(RandomMat(113, 111, 32), 0, 0);
    perf_pooling(RandomMat(57, 55, 64), 1, 1);

    return 0;
}

} // namespace perf_cuda_pooling
#endif // NCNN_CUDA
