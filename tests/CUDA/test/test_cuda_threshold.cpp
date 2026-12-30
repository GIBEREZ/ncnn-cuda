// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_threshold {

using namespace cuda_test;

extern const char layer[] = "Threshold";

static int test_cuda_threshold(const ncnn::Mat& a, float threshold)
{
    ncnn::ParamDict pd;
    pd.set(0, threshold);
    return test_layer(layer, pd, {}, a, "threshold=%g", threshold);
}

int run()
{
    return 0
           || test_cuda_threshold(make_input(ncnn::Mat(1), 0.f), 0.f)
           || test_cuda_threshold(make_input(ncnn::Mat(129), 1.f), 0.5f)
           || test_cuda_threshold(RandomMat(17, 9), -0.3f)
           || test_cuda_threshold(RandomMat(5, 7, 13), 1.f)
           || test_cuda_threshold(RandomMat(7, 3, 5, 11), 0.2f);
}

} // namespace test_cuda_threshold
#endif // NCNN_CUDA
