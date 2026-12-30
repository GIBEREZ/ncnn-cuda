// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_clip {

using namespace cuda_test;

extern const char layer[] = "Clip";

static int test_cuda_clip(const ncnn::Mat& a, float lower, float upper)
{
    ncnn::ParamDict pd;
    pd.set(0, lower);
    pd.set(1, upper);
    return test_layer(layer, pd, {}, a, "lower=%g upper=%g", lower, upper);
}

static int test_cuda_clip_lower_upper()
{
    const ncnn::Mat a = RandomMat(129);
    const ncnn::Mat b = RandomMat(7, 5, 3);

    return 0
           || test_cuda_clip(a, -0.25f, 0.25f)
           || test_cuda_clip(b, -0.25f, 0.25f)
           || test_cuda_clip(a, -0.5f, 0.75f)
           || test_cuda_clip(b, -0.5f, 0.75f);
}

int run()
{
    return test_cuda_clip_lower_upper()
           || test_layer(layer, {}, {}, make_input(ncnn::Mat(1), 0.f))
           || test_cuda_clip(make_input(ncnn::Mat(33, 3), 4.f), -0.1234f, 0.5432f)
           || test_cuda_clip(make_input(ncnn::Mat(9, 3, 5, 3), 4.f), 0.25f, 0.25f)
           || test_cuda_clip(make_input(ncnn::Mat(1025), 4.f), -2.f, 1.5f);
}

} // namespace test_cuda_clip
#endif // NCNN_CUDA
