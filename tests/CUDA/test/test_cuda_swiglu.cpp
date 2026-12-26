// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_swiglu {

using namespace cuda_test;

extern const char layer[] = "SwiGLU";

static int test_cuda_swiglu(float scale, float offset, float limit)
{
    ncnn::ParamDict pd;
    pd.set(0, scale);
    pd.set(1, offset);
    pd.set(2, limit);
    return test_layer(layer, pd, {}, {RandomMat(17, 5), RandomMat(17, 5)}, 1,
                      "scale=%g offset=%g limit=%g", scale, offset, limit);
}

static int test_cuda_swiglu_activation()
{
    return 0
           || test_cuda_swiglu(1.f, 0.f, 0.f)
           || test_cuda_swiglu(1.702f, 1.f, 0.75f);
}

int run()
{
    return test_cuda_swiglu_activation();
}

} // namespace test_cuda_swiglu
#endif // NCNN_CUDA
