// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_memorydata {

static void perf_memorydata(int w, int h, int c)
{
    const bool bytes = layer_perf::current_precision() == layer_perf::Precision::int8;
    const size_t elemsize = bytes ? 1u : 4u;
    ncnn::Mat model(w, h, c, elemsize);
    for (int q = 0; q < c; ++q)
    {
        ncnn::Mat channel = model.channel(q);
        for (int i = 0; i < w * h; ++i)
        {
            const int value = (13 * i + 7 * q) % 193 - 96;
            if (bytes) static_cast<signed char*>(channel.data)[i] = (signed char)value;
            else static_cast<float*>(channel.data)[i] = value / 13.f;
        }
    }
    ncnn::ParamDict pd;
    pd.set(0, w);
    pd.set(1, h);
    pd.set(2, c);
    pd.set(21, bytes ? 3 : 1);
    perf_layer("MemoryData", pd, {model}, std::vector<ncnn::Mat>(), 1,
               "model=[%dx%dx%d] load_type=%d", w, h, c, bytes ? 3 : 1);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_memorydata(1, 1, 1);
        perf_memorydata(17, 19, 13);
        perf_memorydata(56, 56, 64);
    });
}

} // namespace perf_cuda_memorydata

int main()
{
    return perf_cuda_memorydata::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
