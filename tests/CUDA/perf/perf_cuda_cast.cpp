// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_cast {

using namespace cuda_test;

extern const char layer[] = "Cast";

static void perf_cast(ncnn::Mat input)
{
    const Precision precision = current_precision();
    const int from = precision == Precision::fp32 ? 1 : precision == Precision::fp16 ? 2 : precision == Precision::bf16 ? 4 : 3;
    const int to = from == 1 ? 2 : 1;
    for (int q = 0; q < input.c; ++q)
    {
        float* values = input.channel(q);
        for (int i = 0; i < input.w * input.h * input.d; ++i)
            values[i] = ((i * 7 + q * 31) % 223 - 111) * 0.25f;
    }
    ncnn::ParamDict pd;
    pd.set(0, from);
    pd.set(1, to);
    perf_layer(layer, pd, {}, input, "type_from=%d type_to=%d", from, to);
}

int run()
{
    perf_cast(ncnn::Mat(257));
    perf_cast(ncnn::Mat(17, 19, 13));
    perf_cast(ncnn::Mat(56, 56, 32));
    return 0;
}

} // namespace perf_cuda_cast
#endif // NCNN_CUDA
