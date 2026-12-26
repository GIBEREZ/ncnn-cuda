// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_pixelshuffle {

using namespace cuda_test;

extern const char layer[] = "PixelShuffle";

static void perf_pixelshuffle(const ncnn::Mat& a, int upscale_factor, int mode)
{
    ncnn::ParamDict pd;
    pd.set(0, upscale_factor);
    pd.set(1, mode);

    std::vector<ncnn::Mat> weights;

    perf_layer(layer, pd, weights, a, "factor=%d mode=%d", upscale_factor, mode);
}

int run()
{
    perf_pixelshuffle(make_input(ncnn::Mat(56, 56, 64)), 2, 0);
    perf_pixelshuffle(make_input(ncnn::Mat(28, 28, 128)), 2, 0);
    perf_pixelshuffle(make_input(ncnn::Mat(56, 56, 144)), 3, 0);
    perf_pixelshuffle(make_input(ncnn::Mat(56, 56, 64)), 2, 1);
    return 0;
}

} // namespace perf_cuda_pixelshuffle
#endif // NCNN_CUDA
