// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_requantize {

static void perf_requantize(int w, int h, int c, bool per_channel, bool bias, int activation)
{
    ncnn::Mat input(w, h, c);
    const int channels = per_channel ? c : 1;
    ncnn::Mat scale(channels);
    ncnn::Mat output_scale(channels);
    ncnn::Mat offsets(channels);
    for (int q = 0; q < channels; ++q)
    {
        scale[q] = 0.125f * (1 + q % 4);
        output_scale[q] = 2.f + 0.5f * (q % 3);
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
    pd.set(1, channels);
    pd.set(2, bias ? channels : 0);
    pd.set(3, activation);
    std::vector<ncnn::Mat> weights = {scale, output_scale};
    if (bias) weights.push_back(offsets);
    perf_layer("Requantize", pd, weights, input, "scales=%d bias=%d activation=%d", channels, bias ? channels : 0, activation);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_requantize(1, 1, 1, false, false, 0);
        perf_requantize(17, 19, 13, true, true, 1);
        perf_requantize(56, 56, 32, false, true, 0);
    });
}

} // namespace perf_cuda_requantize

int main()
{
    return perf_cuda_requantize::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
