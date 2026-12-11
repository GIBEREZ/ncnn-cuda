// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_argmax {

static ncnn::Mat argmax_input(int size)
{
    ncnn::Mat a(size);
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

    perf_layer("ArgMax", pd, weights, a, "topk=%d out_max_val=%d", topk, out_max_val);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_argmax(argmax_input(1), 0, 1);
        perf_argmax(argmax_input(257), 1, 3);
        perf_argmax(argmax_input(100000), 0, 1);
        perf_argmax(argmax_input(100000), 0, 5);
        perf_argmax(argmax_input(100000), 1, 5);
    });
}

} // namespace perf_cuda_argmax

int main()
{
    return perf_cuda_argmax::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
