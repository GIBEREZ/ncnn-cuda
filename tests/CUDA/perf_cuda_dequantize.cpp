// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_dequantize {

static void perf_dequantize(int w, int h, int c, bool per_channel, bool bias)
{
    ncnn::Mat input(w, h, c);
    const int channels = per_channel ? c : 1;
    ncnn::Mat scale(channels);
    ncnn::Mat offsets(channels);
    for (int q = 0; q < channels; ++q)
    {
        scale[q] = 0.125f * (1 + q % 4);
        offsets[q] = (q % 5 - 2) * 0.25f;
    }
    for (int q = 0; q < c; ++q)
    {
        int* values = input.channel(q);
        for (int i = 0; i < w * h; ++i)
            values[i] = (i * 17 + q * 37) % 2039 - 1019;
    }
    ncnn::ParamDict pd;
    pd.set(0, channels);
    pd.set(1, bias ? channels : 0);
    std::vector<ncnn::Mat> weights = {scale};
    if (bias) weights.push_back(offsets);
    perf_layer("Dequantize", pd, weights, input, "scales=%d bias=%d", channels, bias ? channels : 0);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_dequantize(1, 1, 1, false, false);
        perf_dequantize(17, 19, 13, true, true);
        perf_dequantize(56, 56, 32, false, true);
    });
}

} // namespace perf_cuda_dequantize

int main()
{
    return perf_cuda_dequantize::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
