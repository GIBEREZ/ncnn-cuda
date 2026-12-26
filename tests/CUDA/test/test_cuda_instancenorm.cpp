// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_instancenorm {

using namespace cuda_test;

extern const char layer[] = "InstanceNorm";

static int test_cuda_instancenorm(int w, int h, int c, int affine)
{
    ncnn::ParamDict pd;
    pd.set(0, c);
    pd.set(1, 1e-5f);
    pd.set(2, affine);
    std::vector<ncnn::Mat> weights;
    if (affine) weights = {RandomMat(c), RandomMat(c)};
    return test_layer(layer, pd, weights, RandomMat(w, h, c), "affine=%d", affine);
}

static int test_cuda_instancenorm_affine()
{
    return 0
           || test_cuda_instancenorm(7, 5, 3, 0)
           || test_cuda_instancenorm(7, 5, 3, 1)
           || test_cuda_instancenorm(17, 13, 8, 1);
}

int run()
{
    return test_cuda_instancenorm_affine();
}

} // namespace test_cuda_instancenorm
#endif // NCNN_CUDA
