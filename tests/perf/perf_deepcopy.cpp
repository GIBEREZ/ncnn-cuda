// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_deepcopy(const ncnn::Mat& a, const char* case_name)
{
    ncnn::ParamDict pd;
    std::vector<ncnn::Mat> weights(0);

    perf_layer("DeepCopy", pd, weights, a, "case=%s", case_name);
}

int main()
{
    perf_deepcopy(PerfMat(4096), "vector");
    perf_deepcopy(PerfMat(64, 64), "matrix");
    perf_deepcopy(PerfMat(80, 80, 144), "channels");
    perf_deepcopy(PerfMat(32, 30, 4, 64), "4d");
    perf_deepcopy(PerfMat(47, 53, 64), "channels_padded");
    perf_deepcopy(PerfMat(13, 11, 5, 48), "4d_padded");
    return 0;
}
