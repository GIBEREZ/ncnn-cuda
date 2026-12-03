// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_noop(const ncnn::Mat& a)
{
    ncnn::ParamDict pd;
    std::vector<ncnn::Mat> weights(0);

    perf_layer("Noop", pd, weights, a, NULL);
}

int main()
{
    perf_noop(PerfMat(5120, 1));
    perf_noop(PerfMat(5120, 64));
    perf_noop(PerfMat(5120, 256));
    perf_noop(PerfMat(5120, 1024));
    perf_noop(PerfMat(127));
    perf_noop(PerfMat(17, 12));
    perf_noop(PerfMat(7, 9, 13));
    perf_noop(PerfMat(3, 5, 2, 7));

    return 0;
}
