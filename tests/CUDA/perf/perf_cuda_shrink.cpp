// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_shrink {

using namespace cuda_test;

extern const char layer[] = "Shrink";

static void perf_shrink(const ncnn::Mat& a, float bias, float threshold)
{
    ncnn::ParamDict pd;
    pd.set(0, bias);
    pd.set(1, threshold);
    perf_layer(layer, pd, {}, a, "bias=%g threshold=%g", bias, threshold);
}

int run()
{
    perf_shrink(RandomMat(57, 55, 64), 0.f, 0.5f);
    perf_shrink(RandomMat(28, 28, 128), 0.25f, 0.25f);

    return 0;
}

} // namespace perf_cuda_shrink
#endif // NCNN_CUDA
