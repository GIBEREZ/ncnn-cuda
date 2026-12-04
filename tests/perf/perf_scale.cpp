// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_scale_model(const ncnn::Mat& a, int bias_term)
{
    int scale_data_size;
    if (a.dims == 1) scale_data_size = a.w;
    if (a.dims == 2) scale_data_size = a.h;
    if (a.dims == 3) scale_data_size = a.c;
    if (a.dims == 4) scale_data_size = a.c;

    ncnn::ParamDict pd;
    pd.set(0, scale_data_size);
    pd.set(1, bias_term);

    std::vector<ncnn::Mat> weights(bias_term ? 2 : 1);
    weights[0] = PerfMat(scale_data_size, 0.25f);
    if (bias_term)
        weights[1] = PerfMat(scale_data_size, 0.125f);

    perf_layer("Scale", pd, weights, a, "model bias=%d", bias_term);
}

static void perf_scale_dynamic(const ncnn::Mat& a)
{
    int scale_data_size;
    if (a.dims == 1) scale_data_size = a.w;
    if (a.dims == 2) scale_data_size = a.h;
    if (a.dims == 3) scale_data_size = a.c;
    if (a.dims == 4) scale_data_size = a.c;

    ncnn::ParamDict pd;
    pd.set(0, -233);
    pd.set(1, 0);

    std::vector<ncnn::Mat> inputs(2);
    inputs[0] = a;
    inputs[1] = PerfMat(scale_data_size, 0.25f);

    perf_layer("Scale", pd, std::vector<ncnn::Mat>(), inputs, 1, "dynamic");
}

int main()
{
    perf_scale_model(PerfMat(128), 0);
    perf_scale_model(PerfMat(127), 1);
    perf_scale_model(PerfMat(17, 12), 1);
    perf_scale_model(PerfMat(56, 56, 64), 0);
    perf_scale_model(PerfMat(28, 28, 128), 1);
    perf_scale_model(PerfMat(19, 15, 13), 1);
    perf_scale_model(PerfMat(14, 14, 4, 64), 1);
    perf_scale_dynamic(PerfMat(56, 56, 64));
    perf_scale_dynamic(PerfMat(3, 5, 3, 13));

    return 0;
}
