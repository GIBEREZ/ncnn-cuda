// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_flatten {


static ncnn::Mat make_input(int w, int h, int c)
{
    ncnn::Mat m(w, h, c);
    for (int q = 0; q < c; q++)
    {
        float* ptr = m.channel(q);
        for (int i = 0; i < w * h; i++)
        {
            ptr[i] = (float)((q * 17 + i * 13) % 101) * 0.03125f - 1.5f;
        }
    }
    return m;
}

static void perf_flatten(int w, int h, int c)
{
    const ncnn::ParamDict pd;
    const std::vector<ncnn::Mat> weights;
    perf_layer("Flatten", pd, weights, make_input(w, h, c), nullptr);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_flatten(4096, 1, 32);
        perf_flatten(512, 128, 16);
    });
}

} // namespace perf_cuda_flatten

int main()
{
    return perf_cuda_flatten::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
