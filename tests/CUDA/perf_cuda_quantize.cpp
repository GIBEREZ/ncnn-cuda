// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_quantize {

static void perf_quantize(int w, int h, int c, bool per_channel)
{
    ncnn::Mat input(w, h, c);
    const int channels = per_channel ? c : 1;
    ncnn::Mat scale(channels);
    for (int q = 0; q < channels; ++q)
    {
        scale[q] = 1.f + 0.25f * (q % 4);
    }
    for (int q = 0; q < c; ++q)
    {
        float* values = input.channel(q);
        for (int i = 0; i < w * h; ++i)
            values[i] = ((i * 7 + q * 13) % 613 - 306) * 0.5f;
    }
    ncnn::ParamDict pd;
    pd.set(0, channels);
    std::vector<ncnn::Mat> weights = {scale};
    perf_layer("Quantize", pd, weights, input, "scales=%d", channels);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_quantize(1, 1, 1, false);
        perf_quantize(17, 19, 13, true);
        perf_quantize(56, 56, 32, false);
    });
}

} // namespace perf_cuda_quantize

int main()
{
    return perf_cuda_quantize::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
