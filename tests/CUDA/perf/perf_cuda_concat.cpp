// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_concat {

using namespace cuda_test;

extern const char layer[] = "Concat";

static void perf_concat(const std::vector<ncnn::Mat>& inputs, int axis)
{
    ncnn::ParamDict pd;
    pd.set(0, axis);
    perf_layer(layer, pd, {}, inputs, 1, "axis=%d", axis);
}

int run()
{
    perf_concat({RandomMat(57, 55, 32), RandomMat(57, 55, 64)}, 0);
    perf_concat({RandomMat(128, 1024), RandomMat(64, 1024)}, 1);
    perf_concat({RandomMat(28, 56, 64), RandomMat(20, 56, 64)}, -1);
    perf_concat({RandomMat(31, 55, 64), RandomMat(21, 55, 64)}, -1);
    perf_concat({RandomMat(160, 160, 16), RandomMat(160, 160, 16), RandomMat(160, 160, 16)}, 0);
    perf_concat({RandomMat(6400, 4), RandomMat(1600, 4), RandomMat(400, 4)}, 1);
    perf_concat({RandomMat(6400, 80), RandomMat(1600, 80), RandomMat(400, 80)}, 1);
    perf_concat({RandomMat(8400, 4), RandomMat(8400, 80)}, 0);

    return 0;
}

} // namespace perf_cuda_concat
#endif // NCNN_CUDA
