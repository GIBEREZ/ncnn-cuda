// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_layernorm {

using namespace cuda_test;

extern const char layer[] = "LayerNorm";

static int test_cuda_layernorm(const ncnn::Mat& a, int size, int affine)
{
    ncnn::ParamDict pd;
    pd.set(0, size);
    pd.set(1, 1e-5f);
    pd.set(2, affine);
    std::vector<ncnn::Mat> weights;
    if (affine) weights = {RandomMat(size), RandomMat(size)};
    return test_layer(layer, pd, weights, a, "size=%d affine=%d", size, affine);
}

static int test_cuda_layernorm_affine()
{
    return 0
           || test_cuda_layernorm(RandomMat(17), 17, 0)
           || test_cuda_layernorm(RandomMat(17), 17, 1)
           || test_cuda_layernorm(RandomMat(13, 7), 13, 1);
}

static int test_cuda_layernorm_axis()
{
    return 0
           || test_cuda_layernorm(RandomMat(13, 7, 3), 13, 1)
           || test_cuda_layernorm(RandomMat(13, 7, 3), 91, 1)
           || test_cuda_layernorm(RandomMat(255, 13), 255, 1)
           || test_cuda_layernorm(RandomMat(256, 128), 256, 0)
           || test_cuda_layernorm(RandomMat(257, 128), 257, 1)
           || test_cuda_layernorm(RandomMat(768, 1), 768, 1)
           || test_cuda_layernorm(RandomMat(1024, 1), 1024, 0)
           || test_cuda_layernorm(RandomMat(1025, 3), 1025, 1)
           || test_cuda_layernorm(RandomMat(4096, 32), 4096, 1)
           || test_cuda_layernorm(RandomMat(4096, 128), 4096, 1)
           || test_cuda_layernorm(RandomMat(5120, 1), 5120, 1)
           || test_cuda_layernorm(RandomMat(16384, 1), 16384, 1);
}

int run()
{
    return 0
           || test_cuda_layernorm_affine()
           || test_cuda_layernorm_axis()
           || test_cuda_layernorm(RandomMat(1), 1, 0)
           || test_cuda_layernorm(RandomMat(64, 7), 64, 1)
           || test_cuda_layernorm(RandomMat(128, 9), 128, 0)
           || test_cuda_layernorm(RandomMat(13, 7, 5, 3), 13, 1)
           || test_cuda_layernorm(RandomMat(13, 7, 5, 3), 91, 0)
           || test_cuda_layernorm(RandomMat(13, 7, 5, 3), 455, 1);
}

} // namespace test_cuda_layernorm
#endif // NCNN_CUDA
