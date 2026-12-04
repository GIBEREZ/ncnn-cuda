// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_dropout(const ncnn::Mat& a, float scale)
{
    ncnn::ParamDict pd;
    pd.set(0, scale);

    std::vector<ncnn::Mat> weights(0);

    perf_layer("Dropout", pd, weights, a, "scale=%.1f", scale);
}

int main()
{
    perf_dropout(PerfMat(128), 1.f);
    perf_dropout(PerfMat(127), 0.5f);
    perf_dropout(PerfMat(17, 15), 0.7f);
    perf_dropout(PerfMat(7, 9, 12), 0.3f);
    perf_dropout(PerfMat(3, 4, 5, 13), 0.2f);
    perf_dropout(PerfMat(56, 56, 64), 0.2f);
    perf_dropout(PerfMat(28, 28, 128), 0.3f);
    perf_dropout(PerfMat(14, 14, 256), 0.5f);
    perf_dropout(PerfMat(7, 7, 512), 0.6f);

    return 0;
}
