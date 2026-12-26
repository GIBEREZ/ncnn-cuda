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

static int test_cuda_dequantize_scales()
{
    return 0
           || test_cuda_dequantize(1, false)
           || test_cuda_dequantize(1, true)
           || test_cuda_dequantize(5, false)
           || test_cuda_dequantize(5, true);
}

int run()
{
    return test_cuda_dequantize_scales();
}

} // namespace test_cuda_dequantize
#endif // NCNN_CUDA
