// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_reorg {

using namespace cuda_test;

extern const char layer[] = "Reorg";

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
    perf_layer(layer, pd, weights, make_input(w, h, c), "stride=%d mode=%d", stride, mode);
}

int run()
{
    perf_reorg(64, 64, 32, 2, 0);
    perf_reorg(64, 64, 32, 2, 1);
    perf_reorg(45, 45, 64, 3, 0);
    perf_reorg(45, 45, 64, 3, 1);
    perf_reorg(65, 63, 32, 2, 0);
    perf_reorg(64, 64, 32, 4, 1);
    perf_reorg(65, 65, 32, 5, 0);
    return 0;
}

} // namespace perf_cuda_reorg
#endif // NCNN_CUDA
