// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_pixelshuffle {

static void perf_pixelshuffle(const ncnn::Mat& a, int upscale_factor, int mode)
{
    ncnn::ParamDict pd;
    pd.set(0, upscale_factor);
    pd.set(1, mode);

    std::vector<ncnn::Mat> weights;

    perf_layer("PixelShuffle", pd, weights, a, "factor=%d mode=%d", upscale_factor, mode);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_pixelshuffle(layer_perf::make_input(ncnn::Mat(56, 56, 64)), 2, 0);
        perf_pixelshuffle(layer_perf::make_input(ncnn::Mat(28, 28, 128)), 2, 0);
        perf_pixelshuffle(layer_perf::make_input(ncnn::Mat(56, 56, 144)), 3, 0);
        perf_pixelshuffle(layer_perf::make_input(ncnn::Mat(56, 56, 64)), 2, 1);
    });
}

} // namespace perf_cuda_pixelshuffle

int main()
{
    return perf_cuda_pixelshuffle::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
