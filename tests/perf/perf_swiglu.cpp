// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_swiglu(const ncnn::Mat& gate, const ncnn::Mat& up, float sigmoid_scale, float up_offset, float activation_limit)
{
    ncnn::ParamDict pd;
    pd.set(0, sigmoid_scale);
    pd.set(1, up_offset);
    pd.set(2, activation_limit);

    std::vector<ncnn::Mat> weights(0);
    std::vector<ncnn::Mat> inputs(2);
    inputs[0] = gate;
    inputs[1] = up;

    perf_layer("SwiGLU", pd, weights, inputs, 1, "scale=%.3f offset=%.1f limit=%.1f", sigmoid_scale, up_offset, activation_limit);
}

static void perf_swiglu(const ncnn::Mat& gate, float sigmoid_scale, float up_offset, float activation_limit)
{
    perf_swiglu(gate, gate, sigmoid_scale, up_offset, activation_limit);
}

int main()
{
    // Common feed-forward hidden and intermediate dimensions for batch=1 inference.
    perf_swiglu(PerfMat(1024), 1.f, 0.f, 0.f);
    perf_swiglu(PerfMat(2048), 1.f, 0.f, 0.f);
    perf_swiglu(PerfMat(4096), 1.f, 0.f, 0.f);
    perf_swiglu(PerfMat(5120), 1.f, 0.f, 0.f);
    perf_swiglu(PerfMat(8192), 1.f, 0.f, 0.f);
    perf_swiglu(PerfMat(14336), 1.f, 0.f, 0.f);
    perf_swiglu(PerfMat(4096, 1024), 1.f, 0.f, 0.f);
    perf_swiglu(PerfMat(4096), 1.702f, 1.f, 7.f);
    perf_swiglu(PerfMat(4096), 1.f, 0.f, 10.f);

    return 0;
}
