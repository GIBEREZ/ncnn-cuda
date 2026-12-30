// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_packing {

using namespace cuda_test;

extern const char layer[] = "Packing";

static ncnn::Mat make_pack1_input(int w, int h, int c)
{
    ncnn::Mat m(w, h, c);
    for (int q = 0; q < c; q++)
    {
        float* ptr = m.channel(q);
        for (int i = 0; i < w * h; i++)
        {
            ptr[i] = (float)((q * 59 + i * 37) % 83) * 0.015625f - 0.625f;
        }
    }
    return m;
}

static ncnn::Mat make_pack4_input(int w, int h, int c)
{
    ncnn::Mat m(w, h, c, (size_t)16u, 4);
    float* ptr = m;
    const size_t count = (size_t)m.cstep * m.c * 4;
    for (size_t i = 0; i < count; i++)
        ptr[i] = (float)((i * 41) % 79) * 0.015625f - 0.5f;
    return m;
}

static void perf_packing(const ncnn::Mat& input, int out_elempack)
{
    ncnn::ParamDict pd;
    pd.set(0, out_elempack);
    pd.set(1, 0);
    if (current_precision() == Precision::int8)
    {
        pd.set(2, 4);
        pd.set(3, 4);
    }

    const std::vector<ncnn::Mat> weights;
    perf_layer(layer, pd, weights, input, "in_pack=%d out_pack=%d", input.elempack, out_elempack);
}

int run()
{
    perf_packing(make_pack1_input(64, 64, 128), 4);
    perf_packing(make_pack4_input(64, 64, 32), 1);
    perf_packing(make_pack4_input(64, 64, 32), 8);
    perf_packing(make_pack1_input(63, 65, 128), 4);
    perf_packing(make_pack4_input(63, 65, 32), 1);
    if (current_precision() == Precision::int8)
    {
        const ncnn::Mat input = make_input(ncnn::Mat(63, 65, 128), 127.f);
        ncnn::Mat packed;
        ncnn::convert_packing(input, packed, 8, fp32_options());
        if (packed.empty() || packed.elempack != 8) return 1;
        perf_packing(input, 8);
        perf_packing(packed, 1);
    }
    return 0;
}

} // namespace perf_cuda_packing
#endif // NCNN_CUDA
