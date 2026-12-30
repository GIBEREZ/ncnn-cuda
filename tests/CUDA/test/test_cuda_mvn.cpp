// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_mvn {

using namespace cuda_test;

extern const char layer[] = "MVN";

static int test_cuda_mvn(const ncnn::Mat& a, int normalize, int across, float eps)
{
    ncnn::ParamDict pd;
    pd.set(0, normalize);
    pd.set(1, across);
    pd.set(2, eps);
    return test_layer(layer, pd, {}, a, "normalize=%d across=%d eps=%g", normalize, across, eps);
}

int run()
{
    return 0
           || test_cuda_mvn(RandomMat(1, 1, 1), 1, 0, 0.001f)
           || test_cuda_mvn(RandomMat(5, 4, 3, 3), 0, 0, 0.0001f)
           || test_cuda_mvn(RandomMat(5, 4, 3, 3), 1, 0, 0.001f)
           || test_cuda_mvn(RandomMat(3, 3, 2, 8), 0, 1, 0.0001f)
           || test_cuda_mvn(RandomMat(3, 3, 2, 8), 1, 1, 0.001f)
           || test_cuda_mvn(RandomMat(17, 19, 13), 1, 1, 0.0001f)
           || test_cuda_mvn(RandomMat(31, 17, 11), 1, 0, 0.0001f)
           || test_cuda_mvn(RandomMat(8, 16, 7), 1, 0, 0.001f)
           || test_cuda_mvn(RandomMat(3, 43, 5), 0, 0, 0.001f)
           || test_cuda_mvn(RandomMat(15, 13, 21), 1, 1, 0.0001f)
           || test_cuda_mvn(RandomMat(16, 16, 16), 1, 1, 0.001f)
           || test_cuda_mvn(RandomMat(23, 23, 13), 1, 1, 0.001f)
           || test_cuda_mvn(RandomMat(129, 127, 3), 1, 0, 0.001f)
           || test_cuda_mvn(RandomMat(128, 128, 3), 1, 0, 0.001f)
           || test_cuda_mvn(RandomMat(129, 129, 3), 0, 0, 0.0001f)
           || test_cuda_mvn(RandomMat(127, 125, 31), 0, 1, 0.0001f)
           || test_cuda_mvn(make_input(ncnn::Mat(61, 25, 11), 0.f, -0.5f), 1, 1, 0.001f)
           || test_cuda_mvn(make_input(ncnn::Mat(5, 7, 13), 0.f, 0.5f), 1, 1, 0.001f);
}

} // namespace test_cuda_mvn
#endif // NCNN_CUDA
