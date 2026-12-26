// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_quantize {

using namespace cuda_test;

extern const char layer[] = "Quantize";

static int test_cuda_quantize(int channels, bool per_channel)
{
    const int size = per_channel ? channels : 1;
    ncnn::ParamDict pd;
    pd.set(0, size);
    ncnn::Mat scales(size);
    for (int i = 0; i < size; ++i)
        scales[i] = 1.f + i * 0.25f;

    // Include half steps and both saturation limits.
    ncnn::Mat input(17, 3, channels);
    for (int q = 0; q < channels; ++q)
    {
        float* values = input.channel(q);
        for (int i = 0; i < input.w * input.h; ++i)
            values[i] = ((i * 31 + q * 13) % 613 - 306) * 0.5f;
    }
    return test_layer(layer, pd, {scales}, input, "scales=%d", size);
}

static int test_cuda_quantize_scale()
{
    return 0
           || test_cuda_quantize(1, false)
           || test_cuda_quantize(5, false)
           || test_cuda_quantize(5, true);
}

int run()
{
    return test_cuda_quantize_scale();
}

} // namespace test_cuda_quantize
#endif // NCNN_CUDA
