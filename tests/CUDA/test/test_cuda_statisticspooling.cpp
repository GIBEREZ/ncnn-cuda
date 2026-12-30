// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_statisticspooling {

using namespace cuda_test;

extern const char layer[] = "StatisticsPooling";

static int test_cuda_statisticspooling(const ncnn::Mat& a, int stddev)
{
    ncnn::ParamDict pd;
    pd.set(0, stddev);
    return test_layer(layer, pd, {}, a, "include_stddev=%d", stddev);
}

int run()
{
    return 0
           || test_cuda_statisticspooling(RandomMat(1), 1)
           || test_cuda_statisticspooling(RandomMat(7, 9), 0)
           || test_cuda_statisticspooling(RandomMat(1, 1, 7), 1)
           || test_cuda_statisticspooling(RandomMat(5, 7, 13), 1)
           || test_cuda_statisticspooling(RandomMat(17, 19, 11), 0)
           || test_cuda_statisticspooling(RandomMat(7, 5, 2, 13), 1)
           || test_cuda_statisticspooling(RandomMat(129, 17, 5), 1)
           || test_cuda_statisticspooling(RandomMat(16, 8, 5), 1)
           || test_cuda_statisticspooling(RandomMat(43, 3, 5), 1)
           || test_cuda_statisticspooling(RandomMat(31, 33, 3), 0)
           || test_cuda_statisticspooling(RandomMat(32, 32, 3), 0)
           || test_cuda_statisticspooling(RandomMat(41, 25, 3), 1)
           || test_cuda_statisticspooling(RandomMat(19, 54, 3), 1)
           || test_cuda_statisticspooling(RandomMat(79, 13, 3), 1)
           || test_cuda_statisticspooling(make_input(ncnn::Mat(511, 513, 3), 1.f), 0)
           || test_cuda_statisticspooling(make_input(ncnn::Mat(512, 512, 1), 1.f), 0)
           || test_cuda_statisticspooling(make_input(ncnn::Mat(512, 512, 1), 1.f), 1)
           || test_cuda_statisticspooling(make_input(ncnn::Mat(513, 513, 5), 1.f), 1)
           || test_cuda_statisticspooling(make_input(ncnn::Mat(1024, 768, 3), 1.25f), 1)
           || test_cuda_statisticspooling(make_input(ncnn::Mat(4096, 17, 33), 1.f), 1)
           || test_cuda_statisticspooling(make_input(ncnn::Mat(65535, 1, 3), 1.f), 1)
           || test_cuda_statisticspooling(make_input(ncnn::Mat(65536, 1, 3), 1.f), 1)
           || test_cuda_statisticspooling(make_input(ncnn::Mat(65537, 1, 8), 0.f, -0.25f), 1)
           || test_cuda_statisticspooling(make_input(ncnn::Mat(1025, 257, 3), 0.0078125f, 0.5f), 1)
           || test_cuda_statisticspooling(RandomMat(8191, 1, 5), 1)
           || test_cuda_statisticspooling(RandomMat(8192, 1, 5), 1)
           || test_cuda_statisticspooling(RandomMat(257, 129, 8), 1)
           || test_cuda_statisticspooling(make_input(ncnn::Mat(91, 93, 7), 0.f, -0.25f), 1)
           || test_cuda_statisticspooling(make_input(ncnn::Mat(11, 3, 7), 0.f, -0.25f), 1);
}

} // namespace test_cuda_statisticspooling
#endif // NCNN_CUDA
