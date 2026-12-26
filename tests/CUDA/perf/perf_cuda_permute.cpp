// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_permute {

using namespace cuda_test;

extern const char layer[] = "Permute";

static void perf_permute(const ncnn::Mat& a, int order)
{
    ncnn::ParamDict pd;
    pd.set(0, order);
    perf_layer(layer, pd, {}, a, "order=%d", order);
}

int run()
{
    perf_permute(RandomMat(513, 255), 1);
    perf_permute(RandomMat(55, 57, 64), 3);

    return 0;
}

} // namespace perf_cuda_permute
#endif // NCNN_CUDA
