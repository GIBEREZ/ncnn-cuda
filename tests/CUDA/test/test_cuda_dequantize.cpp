// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_dequantize {

using namespace cuda_test;

extern const char layer[] = "Dequantize";

static int test_cuda_dequantize(int scales, bool bias)
{
    ncnn::Mat input(17, 3, 5);
    for (int q = 0; q < input.c; ++q)
    {
        int* values = input.channel(q);
        for (int i = 0; i < input.w * input.h; ++i)
            values[i] = (i * 47 + q * 37) % 2039 - 1019;
    }

    ncnn::ParamDict pd;
    pd.set(0, scales);
    pd.set(1, bias ? scales : 0);
    std::vector<ncnn::Mat> weights = {make_input(ncnn::Mat(scales), 0.0625f, 0.125f)};
    if (bias) weights.push_back(make_input(ncnn::Mat(scales), 0.5f));
    return test_layer(layer, pd, weights, input, "scales=%d bias=%d", scales, bias);
}

static int test_dequantize_layout(ncnn::Mat input, int scales, int biases, bool limits = true)
{
    // Include values outside the exact integer range of FP32 and keep FP16 outputs finite.
    const int samples[] = {-2147483647 - 1, -16777217, -16777216, -32768, -1, 0, 1, 32767, 16777216, 16777217, 2147483647};
    for (int q = 0; q < input.c; ++q)
    {
        int* ptr = input.channel(q);
        for (int i = 0; i < input.w * input.h * input.d; ++i)
            ptr[i] = limits ? samples[(i + q) % (sizeof(samples) / sizeof(samples[0]))] : (i * 17 + q * 13) % 4093 - 2046;
    }

    ncnn::ParamDict pd;
    pd.set(0, scales);
    pd.set(1, biases);
    ncnn::Mat scale(scales);
    for (int q = 0; q < scales; ++q)
        scale[q] = (1 + q % 4) / (limits ? 262144.f : 64.f);
    std::vector<ncnn::Mat> weights = {scale};
    if (biases) weights.push_back(make_input(ncnn::Mat(biases), 0.5f));
    return test_layer(layer, pd, weights, input, "scales=%d bias=%d %s", scales, biases, limits ? "int32_limits" : "normal_scales");
}

static int test_cuda_dequantize_scales()
{
    // Keep running independent layouts even if one backend reports a mismatch.
    int result = 0;
    result |= test_cuda_dequantize(1, false);
    result |= test_cuda_dequantize(1, true);
    result |= test_cuda_dequantize(5, false);
    result |= test_cuda_dequantize(5, true);
    result |= test_dequantize_layout(ncnn::Mat(1), 1, 0);
    result |= test_dequantize_layout(ncnn::Mat(257), 1, 1);
    result |= test_dequantize_layout(ncnn::Mat(7, 11), 1, 11);
    result |= test_dequantize_layout(ncnn::Mat(32, 11), 11, 1);
    result |= test_dequantize_layout(ncnn::Mat(1, 1, 1031), 1031, 1031);
    result |= test_dequantize_layout(ncnn::Mat(63, 1, 17), 17, 0);
    result |= test_dequantize_layout(ncnn::Mat(64, 1, 17), 17, 1);
    result |= test_dequantize_layout(ncnn::Mat(65, 1, 17), 1, 17);
    result |= test_dequantize_layout(ncnn::Mat(32, 16, 9), 1, 1);
    result |= test_dequantize_layout(ncnn::Mat(7, 11, 9, 5), 5, 5);
    result |= test_dequantize_layout(ncnn::Mat(32, 11), 11, 1, false);
    result |= test_dequantize_layout(ncnn::Mat(1, 1, 1031), 1031, 1031, false);
    result |= test_dequantize_layout(ncnn::Mat(63, 1, 17), 17, 0, false);
    result |= test_dequantize_layout(ncnn::Mat(64, 1, 17), 17, 1, false);
    result |= test_dequantize_layout(ncnn::Mat(7, 11, 9, 5), 5, 5, false);
    return result;
}

int run()
{
    return test_cuda_dequantize_scales();
}

} // namespace test_cuda_dequantize
#endif // NCNN_CUDA
