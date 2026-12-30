// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_pooling {

using namespace cuda_test;

extern const char layer[] = "Pooling";

static void perf_pooling(const ncnn::Mat& a, int type, int global)
{
    ncnn::ParamDict pd;
    pd.set(0, type);
    pd.set(1, 3);
    pd.set(2, 2);
    pd.set(3, 1);
    pd.set(4, global);
    pd.set(5, 0);
    pd.set(6, 1);
    perf_layer(layer, pd, {}, a, "type=%d global=%d", type, global);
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

int run()
{
    if (current_precision() == Precision::int8)
    {
        perf_pooling(signed_codes(ncnn::Mat(113, 111, 32, (size_t)1u)), 0, 0);
        perf_pooling(signed_codes(ncnn::Mat(56, 56, 128, (size_t)1u)), 0, 0);
        perf_pooling(signed_codes(ncnn::Mat(7, 7, 512, (size_t)1u)), 0, 1);
        const ncnn::Mat a = signed_codes(ncnn::Mat(57, 55, 64, (size_t)1u));
        perf_pooling(a, 0, 1);
        ncnn::ParamDict pd;
        pd.set(0, 0);
        pd.set(7, 1);
        pd.set(8, 7);
        pd.set(18, 5);
        perf_layer(layer, pd, {}, a, "adaptive type=0 out=7x5");
        return 0;
    }

    perf_pooling(RandomMat(113, 111, 32), 0, 0);
    perf_pooling(RandomMat(57, 55, 64), 1, 1);

    return 0;
}

} // namespace perf_cuda_pooling
#endif // NCNN_CUDA
