// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static ncnn::Mat make_coefficients(int count)
{
    ncnn::Mat coeffs(count);
    for (int i = 0; i < count; i++)
        coeffs[i] = 0.25f + i * 0.125f;
    return coeffs;
}

static std::vector<ncnn::Mat> make_inputs(int count, int w, int h, int c)
{
    std::vector<ncnn::Mat> inputs(count);
    for (int i = 0; i < count; i++)
        inputs[i] = PerfMat(w, h, c, 0.01f * (i + 1));
    return inputs;
}

static void perf_eltwise(const char* op_name, int op_type, const std::vector<ncnn::Mat>& inputs, const ncnn::Mat& coeffs)
{
    ncnn::ParamDict pd;
    pd.set(0, op_type);
    pd.set(1, coeffs);

    std::vector<ncnn::Mat> weights(0);
    perf_layer("Eltwise", pd, weights, inputs, 1, "%s inputs=%d coeffs=%d", op_name, (int)inputs.size(), coeffs.w);
}

int main()
{
    perf_eltwise("SUM", 1, make_inputs(2, 56, 56, 64), ncnn::Mat());
    perf_eltwise("SUM", 1, make_inputs(2, 28, 28, 128), ncnn::Mat());
    perf_eltwise("SUM", 1, make_inputs(2, 14, 14, 256), ncnn::Mat());
    perf_eltwise("SUM", 1, make_inputs(2, 7, 7, 512), ncnn::Mat());
    perf_eltwise("SUM", 1, make_inputs(2, 56, 56, 64), make_coefficients(2));
    perf_eltwise("PROD", 0, make_inputs(2, 28, 28, 128), ncnn::Mat());
    perf_eltwise("MAX", 2, make_inputs(2, 14, 14, 256), ncnn::Mat());
    perf_eltwise("SUM", 1, make_inputs(3, 56, 56, 64), make_coefficients(3));
    perf_eltwise("PROD", 0, make_inputs(4, 28, 28, 128), ncnn::Mat());
    perf_eltwise("MAX", 2, make_inputs(5, 20, 20, 256), ncnn::Mat());

    {
        std::vector<ncnn::Mat> inputs(5);
        for (int i = 0; i < 5; i++)
            inputs[i] = PerfMat(4096, 0.01f * (i + 1));
        perf_eltwise("SUM", 1, inputs, make_coefficients(5));
    }

    return 0;
}
