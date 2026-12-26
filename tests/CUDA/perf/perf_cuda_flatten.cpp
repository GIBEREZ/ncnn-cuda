// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_flatten {

using namespace cuda_test;

extern const char layer[] = "Flatten";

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
    perf_layer(layer, pd, weights, make_input(w, h, c), nullptr);
}

int run()
{
    perf_flatten(4096, 1, 32);
    perf_flatten(512, 128, 16);
    return 0;
}

} // namespace perf_cuda_flatten
#endif // NCNN_CUDA
