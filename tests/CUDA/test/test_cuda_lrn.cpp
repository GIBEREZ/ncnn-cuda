// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_lrn {

using namespace cuda_test;

extern const char layer[] = "LRN";

static int test_cuda_lrn(const ncnn::Mat& a, int region, int window)
{
    ncnn::ParamDict pd;
    pd.set(0, region);
    pd.set(1, window);
    pd.set(2, 0.25f);
    pd.set(3, 0.75f);
    pd.set(4, 1.f);
    return test_layer(layer, pd, {}, a, "region=%d window=%d", region, window);
}

static int test_cuda_lrn_region()
{
    return 0
           || test_cuda_lrn(RandomMat(9, 5, 7), 0, 3)
           || test_cuda_lrn(RandomMat(9, 5, 7), 0, 5)
           || test_cuda_lrn(RandomMat(9, 5, 7), 1, 3);
}

int run()
{
    return test_cuda_lrn_region();
}

} // namespace test_cuda_lrn
#endif // NCNN_CUDA
