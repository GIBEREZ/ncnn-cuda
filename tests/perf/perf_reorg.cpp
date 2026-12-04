// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_reorg(const ncnn::Mat& a, int stride, int mode)
{
    ncnn::ParamDict pd;
    pd.set(0, stride);
    pd.set(1, mode);

    std::vector<ncnn::Mat> weights(0);

    perf_layer("Reorg", pd, weights, a, "stride=%d mode=%d", stride, mode);
}

int main()
{
    perf_reorg(PerfMat(56, 56, 64), 2, 0);
    perf_reorg(PerfMat(56, 56, 64), 2, 1);
    perf_reorg(PerfMat(26, 26, 256), 2, 0);
    perf_reorg(PerfMat(26, 26, 256), 2, 1);
    perf_reorg(PerfMat(12, 12, 64), 4, 0);
    perf_reorg(PerfMat(12, 12, 64), 4, 1);
    perf_reorg(PerfMat(17, 19, 24), 3, 0);
    return 0;
}
