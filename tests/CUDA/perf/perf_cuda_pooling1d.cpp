// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_pooling1d {

using namespace cuda_test;

extern const char layer[] = "Pooling1D";

static void perf_pooling1d(const ncnn::Mat& input, int type, int kernel, int stride, int pad, int mode,
                            int include_pad, bool global = false, int outw = 0, bool asymmetric = false)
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
    if (asymmetric)
    {
        pd.set(14, 0);
    }
    perf_layer(layer, pd, {}, input, "type=%d k=%d stride=%d pad=%d mode=%d include=%d global=%d adaptive=%d asymmetric=%d",
               type, kernel, stride, pad, mode, include_pad, (int)global, outw, (int)asymmetric);
}

static ncnn::Mat codes(int w, int h, bool negative = false)
{
    ncnn::Mat input(w, h, (size_t)1u);
    for (int y = 0; y < h; ++y)
    {
        signed char* ptr = input.row<signed char>(y);
        for (int x = 0; x < w; ++x)
            ptr[x] = y == 0 ? (signed char)-128 : (signed char)((x * 97 + y * 31) % (negative ? 128 : 256) - 128);
    }
    return input;
}

int run()
{
    if (current_precision() == Precision::int8)
    {
        perf_pooling1d(codes(8192, 64), 0, 2, 2, 0, 1, 0);
        perf_pooling1d(codes(4098, 64), 0, 2, 2, 0, 1, 0);
        perf_pooling1d(codes(4097, 64, true), 0, 3, 2, 1, 0, 0);
        perf_pooling1d(codes(4096, 64, true), 0, 3, 2, 0, 2, 0);
        perf_pooling1d(codes(4096, 64, true), 0, 3, 2, 0, 3, 0);
        perf_pooling1d(codes(4097, 64), 0, 0, 1, 0, 0, 0, true);
        perf_pooling1d(codes(4097, 64), 0, 0, 1, 0, 0, 0, false, 257);
        return 0;
    }

    perf_pooling1d(RandomMat(8192, 64), 0, 2, 2, 0, 1, 0);
    perf_pooling1d(RandomMat(4097, 64), 1, 3, 2, 1, 0, 0);
    perf_pooling1d(RandomMat(4097, 64), 0, 3, 2, 0, 3, 0);
    perf_pooling1d(RandomMat(4097, 64), 1, 3, 1, 0, 2, 1);
    perf_pooling1d(RandomMat(4097, 64), 0, 0, 1, 0, 0, 0, true);
    perf_pooling1d(RandomMat(4097, 64), 1, 0, 1, 0, 0, 0, true);
    perf_pooling1d(RandomMat(4097, 64), 1, 0, 1, 0, 0, 0, false, 257);
    perf_pooling1d(RandomMat(8192, 64), 1, 2, 2, 0, 1, 0);
    return 0;
}

} // namespace perf_cuda_pooling1d
#endif // NCNN_CUDA
