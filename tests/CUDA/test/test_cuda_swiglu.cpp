// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_swiglu {

using namespace cuda_test;

extern const char layer[] = "SwiGLU";

static int test_cuda_swiglu(float scale, float offset, float limit, ncnn::Mat shape = ncnn::Mat())
{
    ncnn::ParamDict pd;
    pd.set(0, scale);
    pd.set(1, offset);
    pd.set(2, limit);
    if (!shape.empty())
    {
        ncnn::Mat up;
        up.create_like(shape);
        return test_layer(layer, pd, {}, {make_input(shape, 12.f), make_input(up, 12.f, 0.f, 31)}, 1,
                          "scale=%g offset=%g limit=%g", scale, offset, limit);
    }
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
    // Exercise independent scale, offset and clamping, including both sides of the limit.
    return test_cuda_swiglu_activation()
           || test_cuda_swiglu(1.f, 0.f, 0.f, ncnn::Mat(1))
           || test_cuda_swiglu(1.f, 0.25f, 0.f, ncnn::Mat(127))
           || test_cuda_swiglu(2.f, 0.f, 0.f, ncnn::Mat(129))
           || test_cuda_swiglu(1.f, 0.f, 10.f, ncnn::Mat(31, 33))
           || test_cuda_swiglu(1.702f, 1.f, 7.f, ncnn::Mat(65, 7))
           || test_cuda_swiglu(1.f, 1.f, -1.f, ncnn::Mat(7, 9, 7))
           || test_cuda_swiglu(1.702f, 1.f, 7.f, ncnn::Mat(5, 7, 3, 8))
           || test_cuda_swiglu(1.f, 0.f, 0.f, ncnn::Mat(3, 5, 7, 5))
           || test_cuda_swiglu(1.f, 0.f, 0.f, ncnn::Mat(56, 56, 64))
           || test_cuda_swiglu(1.702f, 1.f, 7.f, ncnn::Mat(28, 28, 128))
           || test_cuda_swiglu(1.f, 0.f, 10.f, ncnn::Mat(14, 14, 256))
           || test_cuda_swiglu(1.f, 0.f, 0.f, ncnn::Mat(100000));
}

} // namespace test_cuda_swiglu
#endif // NCNN_CUDA
