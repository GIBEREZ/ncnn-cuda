// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_roialign {

using namespace cuda_test;

extern const char layer[] = "ROIAlign";

static int test_cuda_roialign(const ncnn::Mat& a, int pooled, int samples, int aligned, int version)
{
    ncnn::ParamDict pd;
    pd.set(0, pooled);
    pd.set(1, pooled);
    pd.set(2, 1.f);
    pd.set(3, samples);
    pd.set(4, aligned);
    pd.set(5, version);

    ncnn::Mat roi(4);
    roi[0] = 0.5f;
    roi[1] = 1.25f;
    roi[2] = a.w - 1.5f;
    roi[3] = a.h - 1.5f;
    return test_layer(layer, pd, {}, {a, roi}, 1, "pooled=%d samples=%d aligned=%d version=%d",
                      pooled, samples, aligned, version);
}

static int test_cuda_roialign_adaptive()
{
    return 0
           || test_cuda_roialign(RandomMat(13, 9, 3), 3, 0, 0, 0)
           || test_cuda_roialign(RandomMat(17, 13, 5), 5, 0, 1, 1);
}

static int test_cuda_roialign_fixed()
{
    return 0
           || test_cuda_roialign(RandomMat(9, 7, 3), 3, 2, 0, 1)
           || test_cuda_roialign(RandomMat(9, 7, 3), 3, 2, 1, 0);
}

int run()
{
    return 0
           || test_cuda_roialign_adaptive()
           || test_cuda_roialign_fixed()
           || test_cuda_roialign(RandomMat(56, 56, 9), 7, 2, 1, 1)
           || test_cuda_roialign(RandomMat(112, 112, 5), 14, 0, 0, 0)
           || test_cuda_roialign(RandomMat(33, 29, 3), 5, 1, 0, 1)
           || test_cuda_roialign(RandomMat(33, 29, 5), 5, 3, 1, 0)
           || test_cuda_roialign(RandomMat(33, 29, 5), 5, 0, 1, 1)
           || test_cuda_roialign(RandomMat(7, 7, 1), 1, 2, 0, 0)
           || test_cuda_roialign(RandomMat(19, 11, 3), 5, 0, 0, 0)
           || test_cuda_roialign(RandomMat(20, 10, 3), 5, 0, 0, 0)
           || test_cuda_roialign(RandomMat(20, 9, 3), 5, 0, 0, 1);
}

} // namespace test_cuda_roialign
#endif // NCNN_CUDA
