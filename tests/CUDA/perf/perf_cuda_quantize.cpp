// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_quantize {

using namespace cuda_test;

extern const char layer[] = "Quantize";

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
    perf_layer(layer, pd, weights, input, "scales=%d", channels);
}

int run()
{
    perf_quantize(1, 1, 1, false);
    perf_quantize(17, 19, 13, true);
    perf_quantize(56, 56, 32, false);
    return 0;
}

} // namespace perf_cuda_quantize
#endif // NCNN_CUDA
