// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_shufflechannel {

using namespace cuda_test;

extern const char layer[] = "ShuffleChannel";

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
    perf_layer(layer, pd, weights, make_input(w, h, c), "group=%d reverse=%d", group, reverse);
}

int run()
{
    perf_shufflechannel(56, 56, 128, 4, 0);
    perf_shufflechannel(56, 56, 128, 4, 1);
    perf_shufflechannel(32, 32, 64, 8, 0);
    perf_shufflechannel(32, 32, 64, 8, 1);
    return 0;
}

} // namespace perf_cuda_shufflechannel
#endif // NCNN_CUDA
