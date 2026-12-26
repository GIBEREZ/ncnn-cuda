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

static int test_cuda_requantize_scales()
{
    return 0
           || test_cuda_requantize(1, false, 0)
           || test_cuda_requantize(5, true, 0)
           || test_cuda_requantize(5, true, 1);
}

int run()
{
    return test_cuda_requantize_scales();
}

} // namespace test_cuda_requantize
#endif // NCNN_CUDA
