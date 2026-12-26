// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_glu {

using namespace cuda_test;

extern const char layer[] = "GLU";

static void perf_glu(const ncnn::Mat& a, int axis)
{
    ncnn::ParamDict pd;
    pd.set(0, axis);
    perf_layer(layer, pd, {}, a, "axis=%d", axis);
}

int run()
{
    perf_glu(RandomMat(4096, 128), 1);
    perf_glu(RandomMat(55, 57, 128), 0);

    return 0;
}

} // namespace perf_cuda_glu
#endif // NCNN_CUDA
