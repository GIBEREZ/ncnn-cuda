// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_memorydata(const ncnn::Mat& data, const char* case_name)
{
    ncnn::ParamDict pd;
    pd.set(0, data.w);
    if (data.dims >= 2)
        pd.set(1, data.h);
    if (data.dims == 4)
        pd.set(11, data.d);
    if (data.dims >= 3)
        pd.set(2, data.c);
    pd.set(21, 1);

    std::vector<ncnn::Mat> weights(1);
    weights[0] = data;

    const std::vector<ncnn::Mat> inputs;
    perf_layer("MemoryData", pd, weights, inputs, 1, "case=%s data_w=%d data_h=%d data_d=%d data_c=%d dims=%d", case_name, data.w, data.h, data.d, data.c, data.dims);
}

int main()
{
    perf_memorydata(PerfMat(1, 0.25f), "minimum");
    perf_memorydata(PerfMat(127, 0.25f), "unaligned");
    perf_memorydata(PerfMat(7, 15, 0.25f), "generic_2d");
    perf_memorydata(PerfMat(3, 5, 13, 0.25f), "generic_3d");
    perf_memorydata(PerfMat(3, 5, 4, 13, 0.25f), "generic_4d");
    perf_memorydata(PerfMat(2048, 0.25f), "h3_scale");
    perf_memorydata(PerfMat(2048, 5, 0.25f), "h3_registers");

    return 0;
}
