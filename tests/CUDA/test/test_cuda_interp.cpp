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

static ncnn::Mat signed_codes(ncnn::Mat a)
{
    const int size = a.w * a.h * a.d;
    for (int q = 0; q < a.c; q++)
    {
        signed char* p = static_cast<signed char*>(a.data) + q * a.cstep;
        for (int i = 0; i < size; i++)
            p[i] = q == 0 && a.c > 1 ? -128 : (signed char)(((i * 37 + q * 53) & 255) - 128);
        for (size_t i = size; i < a.cstep; i++)
            p[i] = 127;
    }
    return a;
}

static int test_dynamic(const ncnn::Mat& a, const ncnn::Mat& reference)
{
    ncnn::ParamDict pd;
    pd.set(0, 1);
    pd.set(5, 1);
    return test_layer(layer, pd, {}, {a, reference}, 1, "type=1 dynamic");
}

static int test_explicit(const ncnn::Mat& a, int type, int aligned, bool expression)
{
    ncnn::ParamDict pd;
    pd.set(0, type);
    pd.set(6, aligned);
    if (expression)
        pd.set(9, std::string("+(0w,3),+(0h,2)"));
    else
    {
        pd.set(3, 5);
        pd.set(4, 13);
    }
    return test_layer(layer, pd, {}, a, "type=%d aligned=%d expression=%d", type, aligned, expression);
}

int run()
{
    if (current_precision() == Precision::int8)
    {
        const ncnn::Mat a = signed_codes(ncnn::Mat(7, 5, 5, (size_t)1u));
        return 0
               || test_cuda_interp(signed_codes(ncnn::Mat(7, (size_t)1u)), 1, 3.f)
               || test_cuda_interp(signed_codes(ncnn::Mat(9, 5, (size_t)1u)), 1, 1.5f)
               || test_cuda_interp(signed_codes(ncnn::Mat(1, 1, 3, (size_t)1u)), 1, 2.f)
               || test_cuda_interp(a, 1, 1.f)
               || test_cuda_interp(a, 1, 2.f)
               || test_cuda_interp(a, 1, 1.75f)
               || test_cuda_interp(a, 1, 0.5f)
               || test_cuda_interp(signed_codes(ncnn::Mat(34, 9, 7, (size_t)1u)), 1, 2.f)
               || test_dynamic(a, signed_codes(ncnn::Mat(13, 11, 1, (size_t)1u)))
               || test_explicit(a, 1, 0, false)
               || test_explicit(a, 1, 0, true);
    }

    return test_cuda_interp_resize()
           || test_cuda_interp(RandomMat(31, 15, 3), 1, 2.f)
           || test_cuda_interp(RandomMat(32, 16, 7), 1, 2.f)
           || test_cuda_interp(RandomMat(34, 13, 5), 1, 2.f)
           || test_cuda_interp(RandomMat(33, 15, 7), 1, 1.75f)
           || test_cuda_interp(RandomMat(28, 28, 3), 2, 2.f)
           || test_cuda_interp(RandomMat(17, 9, 5), 2, 4.f)
           || test_cuda_interp(RandomMat(3, 3, 3), 3, 2.f)
           || test_cuda_interp(RandomMat(4, 4, 3), 3, 2.f)
           || test_cuda_interp(RandomMat(4, 5, 3), 3, 0.5f)
           || test_cuda_interp(RandomMat(17, 13, 5), 3, 0.5f)
           || test_cuda_interp(RandomMat(56, 56, 3), 3, 0.5f)
           || test_cuda_interp(RandomMat(14, 14, 5), 3, 2.f)
           || test_dynamic(RandomMat(7, 5, 5), RandomMat(13, 11, 1))
           || test_cuda_interp(RandomMat(7), 1, 3.f)
           || test_cuda_interp(RandomMat(9, 5), 1, 1.5f)
           || test_cuda_interp(RandomMat(7, 5, 3), 1, 1.f)
           || test_explicit(RandomMat(7, 5, 3), 1, 0, true)
           || test_explicit(RandomMat(9, 5), 2, 1, false)
           || test_explicit(RandomMat(9, 7, 3), 3, 1, false)
           || test_explicit(RandomMat(1, 5, 3), 2, 0, false);
}

} // namespace test_cuda_interp
#endif // NCNN_CUDA
