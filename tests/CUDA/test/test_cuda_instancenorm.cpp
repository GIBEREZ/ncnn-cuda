// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_instancenorm {

using namespace cuda_test;

extern const char layer[] = "InstanceNorm";

static int test_cuda_instancenorm(int w, int h, int c, int affine, int d = 0)
{
    ncnn::ParamDict pd;
    pd.set(0, c);
    pd.set(1, 1e-5f);
    pd.set(2, affine);
    std::vector<ncnn::Mat> weights;
    if (affine) weights = {RandomMat(c), RandomMat(c)};
    const ncnn::Mat a = d ? RandomMat(w, h, d, c) : RandomMat(w, h, c);
    return test_layer(layer, pd, weights, a, "affine=%d", affine);
}

static int test_cuda_instancenorm_affine()
{
    return 0
           || test_cuda_instancenorm(7, 5, 3, 0)
           || test_cuda_instancenorm(7, 5, 3, 1)
           || test_cuda_instancenorm(17, 13, 8, 1)
           || test_cuda_instancenorm(8, 8, 128, 1)
           || test_cuda_instancenorm(16, 16, 32, 0)
           || test_cuda_instancenorm(32, 32, 32, 1)
           || test_cuda_instancenorm(41, 25, 8, 1)
           || test_cuda_instancenorm(55, 57, 32, 0)
           || test_cuda_instancenorm(64, 64, 128, 1)
           || test_cuda_instancenorm(4097, 1, 3, 1)
           || test_cuda_instancenorm(224, 224, 3, 1);
}

int run()
{
    return 0
           || test_cuda_instancenorm_affine()
           || test_cuda_instancenorm(1, 1, 3, 1)
           || test_cuda_instancenorm(7, 5, 8, 0, 3)
           || test_cuda_instancenorm(7, 5, 9, 1, 3);
}

} // namespace test_cuda_instancenorm
#endif // NCNN_CUDA
