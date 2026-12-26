// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_softplus {

using namespace cuda_test;

extern const char layer[] = "Softplus";

static void perf_softplus(const ncnn::Mat& a)
{
    perf_layer(layer, {}, {}, a);
}

int run()
{
    perf_softplus(RandomMat(57, 55, 64));
    perf_softplus(RandomMat(257, 1024));

    return 0;
}

} // namespace perf_cuda_softplus
#endif // NCNN_CUDA
