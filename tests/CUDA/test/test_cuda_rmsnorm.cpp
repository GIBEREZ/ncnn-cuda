// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_rmsnorm {

using namespace cuda_test;

extern const char layer[] = "RMSNorm";

static int test_cuda_rmsnorm(const ncnn::Mat& a, int size, int affine)
{
    ncnn::ParamDict pd;
    pd.set(0, size);
    pd.set(1, 1e-5f);
    pd.set(2, affine);
    std::vector<ncnn::Mat> weights;
    if (affine) weights = {RandomMat(size)};
    return test_layer(layer, pd, weights, a, "size=%d affine=%d", size, affine);
}

static int test_cuda_rmsnorm_affine()
{
    return 0
           || test_cuda_rmsnorm(RandomMat(17), 17, 0)
           || test_cuda_rmsnorm(RandomMat(17), 17, 1)
           || test_cuda_rmsnorm(RandomMat(13, 7), 13, 1);
}

static int test_cuda_rmsnorm_axis()
{
    return 0
           || test_cuda_rmsnorm(RandomMat(13, 7, 3), 13, 1)
           || test_cuda_rmsnorm(RandomMat(13, 7, 3), 91, 1);
}

int run()
{
    return 0
           || test_cuda_rmsnorm_affine()
           || test_cuda_rmsnorm_axis();
}

} // namespace test_cuda_rmsnorm
#endif // NCNN_CUDA
