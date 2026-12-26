// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_interp {

using namespace cuda_test;

extern const char layer[] = "Interp";

static int test_cuda_interp(const ncnn::Mat& a, int type, float scale)
{
    ncnn::ParamDict pd;
    pd.set(0, type);
    pd.set(1, scale);
    pd.set(2, scale);
    return test_layer(layer, pd, {}, a, "type=%d scale=%g", type, scale);
}

static int test_cuda_interp_resize()
{
    return 0
           || test_cuda_interp(RandomMat(7, 5, 3), 1, 2.f)
           || test_cuda_interp(RandomMat(7, 5, 3), 2, 1.5f)
           || test_cuda_interp(RandomMat(13, 9, 3), 2, 0.5f)
           || test_cuda_interp(RandomMat(13, 9, 3), 3, 2.f);
}

int run()
{
    return test_cuda_interp_resize();
}

} // namespace test_cuda_interp
#endif // NCNN_CUDA
