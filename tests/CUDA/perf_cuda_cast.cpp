// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_cast {

static void perf_cast(ncnn::Mat input)
{
    const layer_perf::Precision precision = layer_perf::current_precision();
    const int from = precision == layer_perf::Precision::fp32 ? 1 : precision == layer_perf::Precision::fp16 ? 2 : precision == layer_perf::Precision::bf16 ? 4 : 3;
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
    perf_layer("Cast", pd, {}, input, "type_from=%d type_to=%d", from, to);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_cast(ncnn::Mat(257));
        perf_cast(ncnn::Mat(17, 19, 13));
        perf_cast(ncnn::Mat(56, 56, 32));
    });
}

} // namespace perf_cuda_cast

int main()
{
    return perf_cuda_cast::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
