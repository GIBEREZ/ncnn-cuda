// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"
#include "stream_check.h"

#if NCNN_CUDA
namespace test_cuda_relu {

using namespace cuda_test;

extern const char layer[] = "ReLU";

static int test_cuda_relu(const ncnn::Mat& a, float slope)
{
    ncnn::ParamDict pd;
    pd.set(0, slope);
    return test_layer(layer, pd, {}, a, "slope=%g", slope);
}

static int test_cuda_relu_slopes(const ncnn::Mat& a)
{
    return 0
           || test_cuda_relu(a, 0.f)
           || (current_precision() != Precision::int8 && test_cuda_relu(a, 0.1f));
}

static int test_cuda_relu_vector_tail()
{
    return 0
           || test_cuda_relu_slopes(make_input(ncnn::Mat(1), 2.f))
           || test_cuda_relu_slopes(make_input(ncnn::Mat(3), 2.f))
           || test_cuda_relu_slopes(make_input(ncnn::Mat(4), 2.f))
           || test_cuda_relu_slopes(make_input(ncnn::Mat(7), 2.f))
           || test_cuda_relu_slopes(make_input(ncnn::Mat(8), 2.f))
           || test_cuda_relu_slopes(make_input(ncnn::Mat(9), 2.f))
           || test_cuda_relu_slopes(make_input(ncnn::Mat(124), 2.f))
           || test_cuda_relu_slopes(make_input(ncnn::Mat(127), 2.f))
           || test_cuda_relu_slopes(make_input(ncnn::Mat(128), 2.f))
           || test_cuda_relu_slopes(make_input(ncnn::Mat(129), 2.f));
}

static int test_cuda_relu_shapes()
{
    return 0
           || test_cuda_relu_slopes(make_input(ncnn::Mat(15, 24), 2.f))
           || test_cuda_relu_slopes(make_input(ncnn::Mat(17, 12), 2.f))
           || test_cuda_relu_slopes(make_input(ncnn::Mat(19, 15), 2.f))
           || test_cuda_relu_slopes(make_input(ncnn::Mat(5, 7, 24), 2.f))
           || test_cuda_relu_slopes(make_input(ncnn::Mat(7, 9, 12), 2.f))
           || test_cuda_relu_slopes(make_input(ncnn::Mat(3, 5, 13), 2.f))
           || test_cuda_relu_slopes(make_input(ncnn::Mat(5, 6, 7, 24), 2.f))
           || test_cuda_relu_slopes(make_input(ncnn::Mat(7, 8, 9, 12), 2.f))
           || test_cuda_relu_slopes(make_input(ncnn::Mat(3, 4, 5, 13), 2.f))
           || test_cuda_relu_slopes(make_input(ncnn::Mat(56, 56, 64), 2.f));
}

static int test_cuda_relu_streams()
{
    return test_check("two independent streams", check_relu_streams);
}

int run()
{
    if (current_precision() == Precision::int8)
    {
        ncnn::Mat values(256, (size_t)1u);
        for (int i = 0; i < values.w; ++i)
            static_cast<signed char*>(values.data)[i] = (signed char)(i - 128);
        if (test_cuda_relu(values, 0.f))
            return 1;
    }
    return 0
           || test_cuda_relu_vector_tail()
           || test_cuda_relu_shapes()
           || test_cuda_relu_streams();
}

} // namespace test_cuda_relu
#endif // NCNN_CUDA
