// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_gridsample {

using namespace cuda_test;

extern const char layer[] = "GridSample";

static void perf_gridsample(const ncnn::Mat& a, int type, int padding, int aligned)
{
    ncnn::ParamDict pd;
    pd.set(0, type);
    pd.set(1, padding);
    pd.set(2, aligned);
    pd.set(3, 0);
    const auto grid = make_input(ncnn::Mat(2, a.w + 2, a.h + 2), 1.25f);
    perf_layer(layer, pd, {}, {a, grid}, 1, "type=%d padding=%d aligned=%d", type, padding, aligned);
}

int run()
{
    perf_gridsample(RandomMat(55, 57, 32), 1, 1, 1);
    perf_gridsample(RandomMat(128, 128, 16), 2, 2, 0);

    return 0;
}

} // namespace perf_cuda_gridsample
#endif // NCNN_CUDA
