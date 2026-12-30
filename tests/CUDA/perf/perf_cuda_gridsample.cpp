// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_gridsample {

using namespace cuda_test;

extern const char layer[] = "GridSample";

static void perf_gridsample(const ncnn::Mat& a, int type, int padding, int aligned)
{
    ncnn::ParamDict pd;
    pd.set(0, type);
    pd.set(1, padding);
    pd.set(2, aligned);
    pd.set(3, 0);
    const auto grid = make_input(ncnn::Mat(2, a.w + 2, a.h + 2), 1.25f);
    perf_layer(layer, pd, {}, {a, grid}, 1, "type=%d padding=%d aligned=%d", type, padding, aligned);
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

int run()
{
    if (current_precision() == Precision::int8)
    {
        perf_gridsample(signed_codes(ncnn::Mat(128, 128, 16, (size_t)1u)), 2, 2, 0);
        perf_gridsample(signed_codes(ncnn::Mat(55, 57, 32, (size_t)1u)), 2, 1, 1);
        ncnn::ParamDict pd;
        pd.set(0, 2);
        pd.set(1, 3);
        pd.set(2, 0);
        pd.set(3, 1);
        const auto volume = signed_codes(ncnn::Mat(25, 23, 9, 16, (size_t)1u));
        const auto grid = RandomMat(27, 25, 11, 3);
        perf_layer(layer, pd, {}, {volume, grid}, 1, "type=2 padding=3 aligned=0 planar=1");
        return 0;
    }

    perf_gridsample(RandomMat(55, 57, 32), 1, 1, 1);
    perf_gridsample(RandomMat(128, 128, 16), 2, 2, 0);

    return 0;
}

} // namespace perf_cuda_gridsample
#endif // NCNN_CUDA
