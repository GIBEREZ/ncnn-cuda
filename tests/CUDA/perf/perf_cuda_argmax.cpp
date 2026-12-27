// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_argmax {

using namespace cuda_test;

extern const char layer[] = "ArgMax";

static ncnn::Mat argmax_input(int size)
{
    ncnn::Mat a(size);
    // CPU ArgMax scans Mat::total(). The async upload copies only valid elements.
    // Keep the padding below every valid input so it cannot win a tie.
    for (size_t i = size; i < a.total(); i++)
        ((float*)a.data)[i] = -1.f;
    float* ptr = a;
    for (int i = 0; i < size; i++)
    {
        ptr[i] = (float)((i * 37 + 11) % 100003);
    }
    return a;
}

static void perf_argmax(const ncnn::Mat& a, int out_max_val, int topk)
{
    ncnn::ParamDict pd;
    pd.set(0, out_max_val);
    pd.set(1, topk);

    std::vector<ncnn::Mat> weights;

    perf_layer(layer, pd, weights, a, "topk=%d out_max_val=%d", topk, out_max_val);
}

int run()
{
    perf_argmax(argmax_input(1), 0, 1);
    perf_argmax(argmax_input(257), 1, 3);
    perf_argmax(argmax_input(100000), 0, 1);
    perf_argmax(argmax_input(100000), 0, 5);
    perf_argmax(argmax_input(100000), 1, 5);
    return 0;
}

} // namespace perf_cuda_argmax
#endif // NCNN_CUDA
