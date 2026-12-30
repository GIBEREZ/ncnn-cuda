// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_pixelshuffle {

using namespace cuda_test;

extern const char layer[] = "PixelShuffle";

static int test_cuda_pixelshuffle(const ncnn::Mat& a, int factor, int mode)
{
    ncnn::ParamDict pd;
    pd.set(0, factor);
    pd.set(1, mode);
    return test_layer(layer, pd, {}, a, "factor=%d mode=%d", factor, mode);
}

static int test_cuda_pixelshuffle_mode()
{
    return 0
           || test_cuda_pixelshuffle(RandomMat(7, 5, 12), 2, 0)
           || test_cuda_pixelshuffle(RandomMat(7, 5, 12), 2, 1)
           || test_cuda_pixelshuffle(RandomMat(1, 1, 1), 1, 0)
           || test_cuda_pixelshuffle(RandomMat(8, 3, 12), 2, 1)
           || test_cuda_pixelshuffle(RandomMat(5, 3, 13), 2, 0)
           || test_cuda_pixelshuffle(RandomMat(5, 3, 13), 2, 1)
           || test_cuda_pixelshuffle(RandomMat(5, 3, 18), 3, 0)
           || test_cuda_pixelshuffle(make_input(ncnn::Mat(12, 5, 27), 127.f), 3, 1)
           || test_cuda_pixelshuffle(RandomMat(3, 5, 32), 4, 0)
           || test_cuda_pixelshuffle(RandomMat(3, 5, 50), 5, 1);
}

int run()
{
    return test_cuda_pixelshuffle_mode();
}

} // namespace test_cuda_pixelshuffle
#endif // NCNN_CUDA
