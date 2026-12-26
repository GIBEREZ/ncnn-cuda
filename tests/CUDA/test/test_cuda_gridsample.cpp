// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_gridsample {

using namespace cuda_test;

extern const char layer[] = "GridSample";

static int test_cuda_gridsample(const ncnn::Mat& a, int type, int padding, int aligned)
{
    ncnn::ParamDict pd;
    pd.set(0, type);
    pd.set(1, padding);
    pd.set(2, aligned);
    pd.set(3, 0);
    const auto grid = make_input(ncnn::Mat(2, a.w + 2, a.h + 2), 1.25f);
    return test_layer(layer, pd, {}, {a, grid}, 1, "type=%d padding=%d aligned=%d", type, padding, aligned);
}

static int test_cuda_gridsample_bilinear()
{
    return 0
           || test_cuda_gridsample(RandomMat(5, 7, 3), 1, 1, 0)
           || test_cuda_gridsample(RandomMat(5, 7, 3), 1, 2, 1);
}

static int test_cuda_gridsample_nearest()
{
    return 0
           || test_cuda_gridsample(RandomMat(9, 5, 3), 2, 3, 0)
           || test_cuda_gridsample(RandomMat(9, 5, 3), 2, 1, 1);
}

static int test_cuda_gridsample_bicubic()
{
    return 0
           || test_cuda_gridsample(RandomMat(7, 5, 4), 3, 2, 0);
}

int run()
{
    return 0
           || test_cuda_gridsample_bilinear()
           || test_cuda_gridsample_nearest()
           || test_cuda_gridsample_bicubic();
}

} // namespace test_cuda_gridsample
#endif // NCNN_CUDA
