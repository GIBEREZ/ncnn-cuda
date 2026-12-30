// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_pooling {

using namespace cuda_test;

extern const char layer[] = "Pooling";

static int test_cuda_pooling(const ncnn::Mat& a, int type, int global)
{
    ncnn::ParamDict pd;
    pd.set(0, type);
    pd.set(1, 3);
    pd.set(2, 2);
    pd.set(3, 1);
    pd.set(4, global);
    pd.set(5, 0);
    pd.set(6, 1);
    return test_layer(layer, pd, {}, a, "type=%d global=%d", type, global);
}

static int test_cuda_pooling_max()
{
    return 0
           || test_cuda_pooling(RandomMat(7, 5, 3), 0, 0)
           || test_cuda_pooling(RandomMat(9, 8, 4), 0, 1);
}

static int test_cuda_pooling_average()
{
    return 0
           || test_cuda_pooling(RandomMat(7, 5, 3), 1, 0)
           || test_cuda_pooling(RandomMat(9, 8, 4), 1, 1);
}

static ncnn::Mat signed_codes(ncnn::Mat a)
{
    const int size = a.w * a.h * a.d;
    for (int q = 0; q < a.c; q++)
    {
        signed char* p = static_cast<signed char*>(a.data) + q * a.cstep;
        for (int i = 0; i < size; i++)
            p[i] = q == 0 ? -128 : (signed char)(((i * 37 + q * 53) & 255) - 128);
        for (size_t i = size; i < a.cstep; i++)
            p[i] = 127;
    }
    return a;
}

static int test_window(const ncnn::Mat& a, int type, int k, int stride, int pad, int mode, int include_pad)
{
    ncnn::ParamDict pd;
    pd.set(0, type);
    pd.set(1, k);
    pd.set(2, stride);
    pd.set(3, pad);
    pd.set(5, mode);
    pd.set(6, include_pad);
    return test_layer(layer, pd, {}, a, "type=%d k=%d stride=%d pad=%d mode=%d include_pad=%d", type, k, stride, pad, mode, include_pad);
}

static int test_adaptive(const ncnn::Mat& a, int type, int w, int h)
{
    ncnn::ParamDict pd;
    pd.set(0, type);
    pd.set(7, 1);
    pd.set(8, w);
    pd.set(18, h);
    return test_layer(layer, pd, {}, a, "adaptive type=%d out=%dx%d", type, w, h);
}

static int test_max_bytes()
{
    const ncnn::Mat a = signed_codes(ncnn::Mat(7, 5, 5, (size_t)1u));
    const ncnn::Mat b = signed_codes(ncnn::Mat(64, 13, 7, (size_t)1u));
    return 0
           || test_window(a, 0, 2, 1, 2, 1, 0)
           || test_window(a, 0, 5, 3, 0, 2, 0)
           || test_window(a, 0, 3, 2, 0, 3, 0)
           || test_window(b, 0, 3, 2, 1, 0, 0)
           || test_window(signed_codes(ncnn::Mat(65, 17, 5, (size_t)1u)), 0, 3, 2, 1, 0, 0)
           || test_window(signed_codes(ncnn::Mat(1, 1, 1, (size_t)1u)), 0, 3, 2, 1, 0, 0)
           || test_cuda_pooling(a, 0, 1)
           || test_cuda_pooling(b, 0, 1)
           || test_cuda_pooling(signed_codes(ncnn::Mat(257, 1, 5, (size_t)1u)), 0, 1)
           || test_cuda_pooling(signed_codes(ncnn::Mat(57, 55, 7, (size_t)1u)), 0, 1)
           || test_adaptive(a, 0, 3, 4)
           || test_adaptive(a, 0, -233, 2)
           || test_adaptive(a, 0, 9, 8)
           || test_adaptive(a, 0, 7, 5);
}

static int test_global(const ncnn::Mat& a, int type)
{
    ncnn::ParamDict pd;
    pd.set(0, type);
    pd.set(4, 1);
    return test_layer(layer, pd, {}, a, "type=%d global=1 pad=0", type);
}

static int test_rectangular(const ncnn::Mat& a)
{
    ncnn::ParamDict pd;
    pd.set(0, 0);
    pd.set(1, 4);
    pd.set(11, 2);
    pd.set(2, 3);
    pd.set(12, 1);
    pd.set(3, 2);
    pd.set(14, 1);
    pd.set(13, 0);
    pd.set(15, 1);
    return test_layer(layer, pd, {}, a, "max k=4x2 stride=3x1 pad=2,1,0,1");
}

int run()
{
    if (current_precision() == Precision::int8)
        return test_max_bytes() || test_rectangular(signed_codes(ncnn::Mat(13, 9, 3, (size_t)1u)));

    // Keep failures visible while still running every independent shape.
    int result = 0;
    result |= test_cuda_pooling_max();
    result |= test_cuda_pooling_average();
    result |= test_window(RandomMat(31, 29, 5), 0, 3, 2, 1, 0, 1);
    result |= test_window(RandomMat(32, 31, 7), 0, 3, 2, 0, 1, 0);
    result |= test_window(RandomMat(63, 31, 3), 0, 3, 2, 1, 0, 1);
    result |= test_window(RandomMat(64, 33, 8), 1, 3, 2, 1, 0, 1);
    result |= test_window(RandomMat(65, 32, 3), 1, 3, 2, 1, 1, 0);
    result |= test_window(RandomMat(113, 111, 5), 0, 3, 2, 1, 0, 1);
    result |= test_window(RandomMat(14, 14, 8), 0, 3, 2, 1, 0, 1);
    result |= test_window(RandomMat(28, 28, 5), 0, 3, 2, 1, 0, 1);
    result |= test_window(RandomMat(56, 56, 7), 0, 3, 2, 1, 0, 1);
    result |= test_window(RandomMat(112, 112, 5), 0, 3, 2, 1, 0, 1);
    result |= test_window(RandomMat(17, 15, 3), 0, 2, 2, 0, 2, 0);
    result |= test_window(RandomMat(9, 8, 4), 0, 5, 2, 0, 3, 0);
    result |= test_cuda_pooling(RandomMat(7, 7, 19), 1, 1);
    result |= test_cuda_pooling(RandomMat(16, 16, 5), 0, 1);
    result |= test_cuda_pooling(RandomMat(257, 1, 3), 1, 1);
    result |= test_cuda_pooling(RandomMat(57, 55, 7), 1, 1);
    result |= test_adaptive(RandomMat(17, 15, 3), 0, 4, 3);
    result |= test_adaptive(RandomMat(17, 15, 3), 1, 4, 3);
    result |= test_global(RandomMat(7, 7, 19), 1);
    result |= test_global(RandomMat(16, 16, 5), 0);
    result |= test_global(RandomMat(257, 1, 3), 1);
    result |= test_global(RandomMat(57, 55, 7), 1);
    result |= test_rectangular(RandomMat(13, 9, 3));
    return result;
}

} // namespace test_cuda_pooling
#endif // NCNN_CUDA
