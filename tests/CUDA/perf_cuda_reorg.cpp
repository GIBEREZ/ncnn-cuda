// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_reorg {


static ncnn::Mat make_input(int w, int h, int c)
{
    ncnn::Mat m(w, h, c);
    for (int q = 0; q < c; q++)
    {
        float* ptr = m.channel(q);
        for (int i = 0; i < w * h; i++)
        {
            ptr[i] = (float)((q * 29 + i * 11) % 113) * 0.01171875f - 0.625f;
        }
    }
    return m;
}

static void perf_reorg(int w, int h, int c, int stride, int mode)
{
    ncnn::ParamDict pd;
    pd.set(0, stride);
    pd.set(1, mode);

    const std::vector<ncnn::Mat> weights;
    perf_layer("Reorg", pd, weights, make_input(w, h, c), "stride=%d mode=%d", stride, mode);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_reorg(64, 64, 32, 2, 0);
        perf_reorg(64, 64, 32, 2, 1);
        perf_reorg(45, 45, 64, 3, 0);
        perf_reorg(45, 45, 64, 3, 1);
    });
}

} // namespace perf_cuda_reorg

int main()
{
    return perf_cuda_reorg::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
