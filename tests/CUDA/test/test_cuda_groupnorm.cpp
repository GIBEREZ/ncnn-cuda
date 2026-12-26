// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_groupnorm {

using namespace cuda_test;

extern const char layer[] = "GroupNorm";

static int test_cuda_groupnorm(int w, int h, int c, int groups, int affine)
{
    ncnn::ParamDict pd;
    pd.set(0, groups);
    pd.set(1, c);
    pd.set(2, 1e-5f);
    pd.set(3, affine);
    std::vector<ncnn::Mat> weights;
    if (affine) weights = {RandomMat(c), RandomMat(c)};
    return test_layer(layer, pd, weights, RandomMat(w, h, c), "groups=%d affine=%d", groups, affine);
}

static int test_cuda_groupnorm_groups()
{
    return 0
           || test_cuda_groupnorm(7, 5, 6, 1, 1)
           || test_cuda_groupnorm(7, 5, 6, 2, 1)
           || test_cuda_groupnorm(9, 5, 12, 4, 0)
           || test_cuda_groupnorm(9, 5, 12, 12, 1);
}

int run()
{
    return test_cuda_groupnorm_groups();
}

} // namespace test_cuda_groupnorm
#endif // NCNN_CUDA
