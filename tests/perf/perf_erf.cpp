// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_erf(const ncnn::Mat& a)
{
    ncnn::ParamDict pd;
    std::vector<ncnn::Mat> weights(0);

    perf_layer("Erf", pd, weights, a, NULL);
}

int main()
{
    perf_erf(PerfMat(1024));
    perf_erf(PerfMat(256, 256));
    perf_erf(PerfMat(56, 56, 64));
    perf_erf(PerfMat(1024, 1024));

    return 0;
}
