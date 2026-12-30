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
    int ret = test_cuda_lrn_region();
    ret |= test_cuda_lrn(RandomMat(1, 1, 1), 0, 1);
    ret |= test_cuda_lrn(RandomMat(2, 3, 4), 0, 5);
    ret |= test_cuda_lrn(RandomMat(7, 5, 5), 0, 5);
    ret |= test_cuda_lrn(RandomMat(8, 3, 65), 0, 3);
    ret |= test_cuda_lrn(RandomMat(17, 5, 128), 0, 5);
    ret |= test_cuda_lrn(RandomMat(17, 5, 129), 0, 4);
    ret |= test_cuda_lrn(RandomMat(3, 5, 512), 0, 5);
    ret |= test_cuda_lrn(RandomMat(3, 5, 513), 0, 5);
    ret |= test_cuda_lrn(RandomMat(1, 1, 3), 1, 3);
    ret |= test_cuda_lrn(RandomMat(2, 5, 7), 1, 3);
    ret |= test_cuda_lrn(RandomMat(15, 13, 3), 1, 4);
    ret |= test_cuda_lrn(RandomMat(16, 16, 4), 1, 3);
    ret |= test_cuda_lrn(RandomMat(33, 17, 7), 1, 3);
    ret |= test_cuda_lrn(RandomMat(64, 64, 7), 1, 3);
    ret |= test_cuda_lrn(RandomMat(65, 64, 7), 1, 3);
    ret |= test_cuda_lrn(RandomMat(5, 3, 769), 0, 3);
    ret |= test_cuda_lrn(RandomMat(5, 3, 1537), 0, 3);
    ret |= test_cuda_lrn(RandomMat(5, 3, 3073), 0, 5);
    ret |= test_cuda_lrn(RandomMat(13, 5, 3), 1, 7);
    ret |= test_cuda_lrn(RandomMat(5, 3, 2, 7), 0, 5);
    ret |= test_cuda_lrn(RandomMat(5, 3, 2, 7), 1, 3);
    return ret;
}

} // namespace test_cuda_lrn
#endif // NCNN_CUDA
