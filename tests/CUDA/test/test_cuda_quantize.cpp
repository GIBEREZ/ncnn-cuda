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

static int test_quantize_layout(ncnn::Mat input, bool per_channel)
{
    const int groups = input.dims == 2 ? input.h : input.c;
    ncnn::Mat scales(per_channel ? groups : 1);
    for (int i = 0; i < scales.w; ++i)
        scales[i] = 1.f + (i % 4) * 0.25f;

    // Include both signs of each tie, adjacent representable values and saturation.
    const float samples[] = {
        -512.f, -127.5f, -127.f, -126.5f, -1.5000001192092896f, -1.5f, -1.4999998807907104f,
        -0.50048828125f, -0.5f, -0.499755859375f, -0.f, 0.f, 0.499755859375f, 0.5f,
        0.50048828125f, 1.4999998807907104f, 1.5f, 1.5000001192092896f, 126.5f, 127.f, 127.5f, 512.f
    };
    for (int q = 0; q < input.c; ++q)
    {
        float* ptr = input.channel(q);
        for (int i = 0; i < input.w * input.h * input.d; ++i)
            ptr[i] = samples[(i + q) % (sizeof(samples) / sizeof(samples[0]))];
    }

    ncnn::ParamDict pd;
    pd.set(0, scales.w);
    return test_layer(layer, pd, {scales}, input, "scales=%d boundaries", scales.w);
}

static int test_cuda_quantize_scale()
{
    return 0
           || test_cuda_quantize(1, false)
           || test_cuda_quantize(5, false)
           || test_cuda_quantize(5, true)
           || test_quantize_layout(ncnn::Mat(1), false)
           || test_quantize_layout(ncnn::Mat(257), false)
           || test_quantize_layout(ncnn::Mat(7, 11), true)
           || test_quantize_layout(ncnn::Mat(32, 11), true)
           || test_quantize_layout(ncnn::Mat(1, 1, 1031), true)
           || test_quantize_layout(ncnn::Mat(63, 1, 17), true)
           || test_quantize_layout(ncnn::Mat(64, 1, 17), true)
           || test_quantize_layout(ncnn::Mat(65, 1, 17), true)
           || test_quantize_layout(ncnn::Mat(32, 16, 9), false)
           || test_quantize_layout(ncnn::Mat(7, 11, 9, 5), true);
}

int run()
{
    return test_cuda_quantize_scale();
}

} // namespace test_cuda_quantize
#endif // NCNN_CUDA
