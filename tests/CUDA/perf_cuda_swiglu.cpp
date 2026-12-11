// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_swiglu {

static void perf_swiglu(const ncnn::Mat& a, const ncnn::Mat& b,
                             float sigmoid_scale, float up_offset, float activation_limit)
{
    ncnn::ParamDict pd;
    pd.set(0, sigmoid_scale);
    pd.set(1, up_offset);
    pd.set(2, activation_limit);

    std::vector<ncnn::Mat> weights;
    std::vector<ncnn::Mat> inputs(2);
    inputs[0] = a;
    inputs[1] = b;

    perf_layer("SwiGLU", pd, weights, inputs, 1, "scale=%.3f offset=%.2f limit=%.2f",
               sigmoid_scale, up_offset, activation_limit);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_swiglu(layer_perf::make_input(ncnn::Mat(56, 56, 64), 4.f), layer_perf::make_input(ncnn::Mat(56, 56, 64), 4.f, 0.f, 31), 1.f, 0.f, 0.f);
        perf_swiglu(layer_perf::make_input(ncnn::Mat(28, 28, 128), 4.f), layer_perf::make_input(ncnn::Mat(28, 28, 128), 4.f, 0.f, 31), 1.702f, 1.f, 7.f);
        perf_swiglu(layer_perf::make_input(ncnn::Mat(14, 14, 256), 4.f), layer_perf::make_input(ncnn::Mat(14, 14, 256), 4.f, 0.f, 31), 1.f, 0.f, 10.f);
        perf_swiglu(layer_perf::make_input(ncnn::Mat(100000), 4.f), layer_perf::make_input(ncnn::Mat(100000), 4.f, 0.f, 31), 1.f, 0.f, 0.f);
    });
}

} // namespace perf_cuda_swiglu

int main()
{
    return perf_cuda_swiglu::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
