// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_groupnorm {

using namespace cuda_test;

extern const char layer[] = "GroupNorm";

static int test_cuda_groupnorm(int w, int h, int c, int groups, int affine, int d = 0)
{
    ncnn::ParamDict pd;
    pd.set(0, groups);
    pd.set(1, c);
    pd.set(2, 1e-5f);
    pd.set(3, affine);
    std::vector<ncnn::Mat> weights;
    if (affine) weights = {RandomMat(c), RandomMat(c)};
    // For ranks one and two, c denotes the outermost extent.
    const ncnn::Mat a = !w ? RandomMat(c) : !h ? RandomMat(w, c) : !d ? RandomMat(w, h, c) : RandomMat(w, h, d, c);
    return test_layer(layer, pd, weights, a, "groups=%d affine=%d", groups, affine);
}

static int test_cuda_groupnorm_groups()
{
    return 0
           || test_cuda_groupnorm(7, 5, 6, 1, 1)
           || test_cuda_groupnorm(7, 5, 6, 2, 1)
           || test_cuda_groupnorm(9, 5, 12, 4, 0)
           || test_cuda_groupnorm(9, 5, 12, 12, 1)
           || test_cuda_groupnorm(8, 8, 64, 4, 1)
           || test_cuda_groupnorm(15, 17, 32, 4, 1)
           || test_cuda_groupnorm(16, 16, 32, 4, 0)
           || test_cuda_groupnorm(28, 28, 32, 4, 1)
           || test_cuda_groupnorm(32, 32, 32, 4, 1)
           || test_cuda_groupnorm(64, 64, 32, 8, 1)
           || test_cuda_groupnorm(57, 55, 32, 4, 0)
           || test_cuda_groupnorm(128, 128, 6, 3, 1)
           || test_cuda_groupnorm(225, 223, 3, 3, 1);
}

int run()
{
    return 0
           || test_cuda_groupnorm_groups()
           || test_cuda_groupnorm(0, 0, 17, 1, 1)
           || test_cuda_groupnorm(9, 0, 12, 3, 0)
           || test_cuda_groupnorm(7, 5, 12, 4, 1, 3)
           || test_cuda_groupnorm(5, 7, 6, 3, 0, 11);
}

} // namespace test_cuda_groupnorm
#endif // NCNN_CUDA
