// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_instancenorm {

using namespace cuda_test;

extern const char layer[] = "InstanceNorm";

static void perf_instancenorm(int w, int h, int c, int affine)
{
    ncnn::ParamDict pd;
    pd.set(0, c);
    pd.set(1, 1e-5f);
    pd.set(2, affine);
    std::vector<ncnn::Mat> weights;
    if (affine) weights = {RandomMat(c), RandomMat(c)};
    perf_layer(layer, pd, weights, RandomMat(w, h, c), "affine=%d", affine);
}

int run()
{
    perf_instancenorm(55, 57, 32, 0);
    perf_instancenorm(28, 28, 128, 1);

    return 0;
}

} // namespace perf_cuda_instancenorm
#endif // NCNN_CUDA
