// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_layernorm {

using namespace cuda_test;

extern const char layer[] = "LayerNorm";

static void perf_layernorm(const ncnn::Mat& a, int size, int affine)
{
    ncnn::ParamDict pd;
    pd.set(0, size);
    pd.set(1, 1e-5f);
    pd.set(2, affine);
    std::vector<ncnn::Mat> weights;
    if (affine) weights = {RandomMat(size), RandomMat(size)};
    perf_layer(layer, pd, weights, a, "size=%d affine=%d", size, affine);
}

int run()
{
    perf_layernorm(RandomMat(257, 128), 257, 1);
    perf_layernorm(RandomMat(1024, 256), 1024, 0);

    return 0;
}

} // namespace perf_cuda_layernorm
#endif // NCNN_CUDA
