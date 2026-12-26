// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_swiglu {

using namespace cuda_test;

extern const char layer[] = "SwiGLU";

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

    perf_layer(layer, pd, weights, inputs, 1, "scale=%.3f offset=%.2f limit=%.2f",
               sigmoid_scale, up_offset, activation_limit);
}

int run()
{
    perf_swiglu(make_input(ncnn::Mat(56, 56, 64), 4.f), make_input(ncnn::Mat(56, 56, 64), 4.f, 0.f, 31), 1.f, 0.f, 0.f);
    perf_swiglu(make_input(ncnn::Mat(28, 28, 128), 4.f), make_input(ncnn::Mat(28, 28, 128), 4.f, 0.f, 31), 1.702f, 1.f, 7.f);
    perf_swiglu(make_input(ncnn::Mat(14, 14, 256), 4.f), make_input(ncnn::Mat(14, 14, 256), 4.f, 0.f, 31), 1.f, 0.f, 10.f);
    perf_swiglu(make_input(ncnn::Mat(100000), 4.f), make_input(ncnn::Mat(100000), 4.f, 0.f, 31), 1.f, 0.f, 0.f);
    return 0;
}

} // namespace perf_cuda_swiglu
#endif // NCNN_CUDA
