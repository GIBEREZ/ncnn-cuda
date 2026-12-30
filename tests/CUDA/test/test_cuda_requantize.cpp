// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_requantize {

using namespace cuda_test;

extern const char layer[] = "Requantize";

static int test_cuda_requantize(int scales, bool bias, int activation)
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
    pd.set(1, scales);
    pd.set(2, bias ? scales : 0);
    pd.set(3, activation);
    std::vector<ncnn::Mat> weights = {make_input(ncnn::Mat(scales), 0.0625f, 0.125f)};
    weights.push_back(make_input(ncnn::Mat(scales), 0.5f, 2.f));
    if (bias) weights.push_back(make_input(ncnn::Mat(scales), 0.5f));
    return test_layer(layer, pd, weights, input, "scales=%d bias=%d activation=%d", scales, bias, activation);
}

static int test_requantize_layout(ncnn::Mat input, int scales_in, int scales_out, int biases, int activation)
{
    const int samples[] = {-2147483647 - 1, -16777217, -255, -253, -7, -3, -1, 0, 1, 3, 7, 253, 255, 16777217, 2147483647};
    for (int q = 0; q < input.c; ++q)
    {
        int* ptr = input.channel(q);
        for (int i = 0; i < input.w * input.h * input.d; ++i)
            ptr[i] = samples[(i + q) % (sizeof(samples) / sizeof(samples[0]))];
    }

    ncnn::Mat in(scales_in), out(scales_out);
    for (int q = 0; q < scales_in; ++q)
        in[q] = 0.25f / (1 << (q % 3));
    for (int q = 0; q < scales_out; ++q)
        out[q] = 2.f + (q % 3) * 0.5f;
    std::vector<ncnn::Mat> weights = {in, out};
    if (biases) weights.push_back(make_input(ncnn::Mat(biases), 0.5f));

    ncnn::ParamDict pd;
    pd.set(0, scales_in);
    pd.set(1, scales_out);
    pd.set(2, biases);
    pd.set(3, activation);
    if (activation == 2 || activation == 3 || activation == 6)
    {
        ncnn::Mat params(2);
        params[0] = activation == 3 ? -3.f : 0.25f;
        params[1] = activation == 3 ? 5.f : 0.5f;
        pd.set(4, params);
    }
    return test_layer(layer, pd, weights, input, "scale_in=%d scale_out=%d bias=%d activation=%d int32_limits", scales_in, scales_out, biases, activation);
}

static int test_cuda_requantize_scales()
{
    return 0
           || test_cuda_requantize(1, false, 0)
           || test_cuda_requantize(5, true, 0)
           || test_cuda_requantize(5, true, 1)
           || test_requantize_layout(ncnn::Mat(1), 1, 1, 0, 0)
           || test_requantize_layout(ncnn::Mat(257), 1, 1, 0, 0)
           || test_requantize_layout(ncnn::Mat(7, 11), 1, 11, 11, 2)
           || test_requantize_layout(ncnn::Mat(32, 11), 11, 1, 1, 3)
           || test_requantize_layout(ncnn::Mat(1, 1, 1031), 1031, 1031, 1031, 1)
           || test_requantize_layout(ncnn::Mat(63, 1, 17), 17, 1, 0, 4)
           || test_requantize_layout(ncnn::Mat(64, 1, 17), 1, 17, 1, 5)
           || test_requantize_layout(ncnn::Mat(65, 1, 17), 1, 1, 17, 6)
           || test_requantize_layout(ncnn::Mat(32, 16, 9), 1, 1, 1, 0)
           || test_requantize_layout(ncnn::Mat(7, 11, 9, 5), 5, 5, 5, 0);
}

int run()
{
    return test_cuda_requantize_scales();
}

} // namespace test_cuda_requantize
#endif // NCNN_CUDA
