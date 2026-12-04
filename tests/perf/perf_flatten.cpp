// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_flatten(const ncnn::Mat& a, const char* case_name)
{
    ncnn::ParamDict pd;
    std::vector<ncnn::Mat> weights(0);

    perf_layer("Flatten", pd, weights, a, "case=%s", case_name);
}

int main()
{
    perf_flatten(PerfMat(4096), "vector");
    perf_flatten(PerfMat(64, 64), "matrix_zero_copy");
    perf_flatten(PerfMat(80, 80, 144), "channels_contiguous");
    perf_flatten(PerfMat(32, 30, 4, 64), "4d_contiguous");
    perf_flatten(PerfMat(47, 53, 64), "channels_padded");
    perf_flatten(PerfMat(13, 11, 5, 48), "4d_padded");
    return 0;
}
