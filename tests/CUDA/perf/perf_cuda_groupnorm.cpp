// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_groupnorm {

using namespace cuda_test;

extern const char layer[] = "GroupNorm";

static void perf_groupnorm(int w, int h, int c, int groups, int affine)
{
    ncnn::ParamDict pd;
    pd.set(0, groups);
    pd.set(1, c);
    pd.set(2, 1e-5f);
    pd.set(3, affine);
    std::vector<ncnn::Mat> weights;
    if (affine) weights = {RandomMat(c), RandomMat(c)};
    perf_layer(layer, pd, weights, RandomMat(w, h, c), "groups=%d affine=%d", groups, affine);
}

int run()
{
    perf_groupnorm(57, 55, 32, 4, 0);
    perf_groupnorm(28, 28, 128, 16, 1);

    return 0;
}

} // namespace perf_cuda_groupnorm
#endif // NCNN_CUDA
