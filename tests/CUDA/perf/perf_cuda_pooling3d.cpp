// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_pooling3d {

using namespace cuda_test;

extern const char layer[] = "Pooling3D";

static void perf_pooling3d(const ncnn::Mat& input, int type, int kernel, int stride, int pad, int mode,
                            int include_pad, bool global = false, int outw = 0, int outh = 0, int outd = 0, bool asymmetric = false)
{
    ncnn::ParamDict pd;
    pd.set(0, type);
    pd.set(1, kernel);
    pd.set(2, stride);
    pd.set(3, pad);
    pd.set(4, (int)global);
    pd.set(5, mode);
    pd.set(6, include_pad);
    pd.set(7, (int)(outw != 0));
    pd.set(8, outw);
    pd.set(18, outh);
    pd.set(28, outd);
    if (asymmetric)
    {
        pd.set(14, 0);
        pd.set(11, 2);
        pd.set(21, 3);
        pd.set(12, 1);
        pd.set(22, 2);
        pd.set(13, 0);
        pd.set(15, 1);
        pd.set(23, 1);
        pd.set(16, 0);
    }
    perf_layer(layer, pd, {}, input, "type=%d k=%d stride=%d pad=%d mode=%d include=%d global=%d adaptive=%dx%dx%d asymmetric=%d",
               type, kernel, stride, pad, mode, include_pad, (int)global, outw, outh, outd, (int)asymmetric);
}

static ncnn::Mat codes(int w, int h, int d, int c, bool negative = false)
{
    ncnn::Mat input(w, h, d, c, (size_t)1u);
    for (int q = 0; q < c; ++q)
    {
        signed char* ptr = input.channel(q);
        for (int i = 0; i < w * h * d; ++i)
            ptr[i] = q == 0 ? (signed char)-128 : (signed char)((i * 97 + q * 31) % (negative ? 128 : 256) - 128);
        // Positive channel padding must never contribute to the max.
        for (size_t i = (size_t)w * h * d; i < input.cstep; ++i)
            ptr[i] = 127;
    }
    return input;
}

int run()
{
    if (current_precision() == Precision::int8)
    {
        perf_pooling3d(codes(48, 40, 16, 16), 0, 2, 2, 0, 1, 0);
        perf_pooling3d(codes(34, 30, 14, 16), 0, 2, 2, 0, 1, 0);
        perf_pooling3d(codes(31, 25, 9, 16, true), 0, 3, 2, 1, 0, 0);
        perf_pooling3d(codes(32, 24, 10, 16, true), 0, 3, 2, 0, 2, 0);
        perf_pooling3d(codes(32, 24, 10, 16, true), 0, 3, 2, 0, 3, 0);
        perf_pooling3d(codes(31, 25, 9, 16), 0, 0, 1, 0, 0, 0, true);
        perf_pooling3d(codes(31, 25, 9, 16), 0, 0, 1, 0, 0, 0, false, 7, 5, 3);
        return 0;
    }

    perf_pooling3d(RandomMat(48, 40, 16, 16), 0, 2, 2, 0, 1, 0);
    perf_pooling3d(RandomMat(31, 25, 9, 16), 1, 3, 2, 1, 0, 0);
    perf_pooling3d(RandomMat(31, 25, 9, 16), 0, 3, 2, 0, 3, 0);
    perf_pooling3d(RandomMat(31, 25, 9, 16), 1, 3, 1, 0, 2, 1);
    perf_pooling3d(RandomMat(31, 25, 9, 16), 0, 0, 1, 0, 0, 0, true);
    perf_pooling3d(RandomMat(31, 25, 9, 16), 1, 0, 1, 0, 0, 0, true);
    perf_pooling3d(RandomMat(31, 25, 9, 16), 1, 0, 1, 0, 0, 0, false, 7, 5, 3);
    perf_pooling3d(RandomMat(48, 40, 16, 16), 1, 2, 2, 0, 1, 0);
    return 0;
}

} // namespace perf_cuda_pooling3d
#endif // NCNN_CUDA
