// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_shufflechannel {


static ncnn::Mat make_input(int w, int h, int c)
{
    ncnn::Mat m(w, h, c);
    for (int q = 0; q < c; q++)
    {
        float* ptr = m.channel(q);
        for (int i = 0; i < w * h; i++)
        {
            ptr[i] = (float)((q * 31 + i * 3) % 103) * 0.015625f - 0.75f;
        }
    }
    return m;
}

static void perf_shufflechannel(int w, int h, int c, int group, int reverse)
{
    ncnn::ParamDict pd;
    pd.set(0, group);
    pd.set(1, reverse);

    const std::vector<ncnn::Mat> weights;
    perf_layer("ShuffleChannel", pd, weights, make_input(w, h, c), "group=%d reverse=%d", group, reverse);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_shufflechannel(56, 56, 128, 4, 0);
        perf_shufflechannel(56, 56, 128, 4, 1);
        perf_shufflechannel(32, 32, 64, 8, 0);
        perf_shufflechannel(32, 32, 64, 8, 1);
    });
}

} // namespace perf_cuda_shufflechannel

int main()
{
    return perf_cuda_shufflechannel::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
