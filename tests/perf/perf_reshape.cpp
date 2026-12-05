// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_reshape_to_height(const ncnn::Mat& a, int outh, const char* case_name)
{
    ncnn::ParamDict pd;
    pd.set(0, -1);
    pd.set(1, outh);

    std::vector<ncnn::Mat> weights(0);
    perf_layer("Reshape", pd, weights, a, "outw=-1 outh=%d case=%s", outh, case_name);
}

int main()
{
    perf_reshape_to_height(PerfMat(8, 8, 144), 144, "small");
    perf_reshape_to_height(PerfMat(40, 40, 144), 144, "medium");
    perf_reshape_to_height(PerfMat(80, 80, 144), 144, "yolov8n");
    perf_reshape_to_height(PerfMat(160, 160, 144), 144, "large");
    ncnn::ParamDict pd;
    pd.set(0, -1);
    perf_layer("Reshape", pd, std::vector<ncnn::Mat>(), PerfMat(960), "outw=-1 case=mobilenet_v3_783");
    return 0;
}
