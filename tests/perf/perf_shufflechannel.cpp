// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_shufflechannel(const ncnn::Mat& a, int group, int reverse)
{
    ncnn::ParamDict pd;
    pd.set(0, group);
    pd.set(1, reverse);

    std::vector<ncnn::Mat> weights(0);

    perf_layer("ShuffleChannel", pd, weights, a, "group=%d reverse=%d", group, reverse);
}

int main()
{
    perf_shufflechannel(PerfMat(28, 28, 116), 2, 0);
    perf_shufflechannel(PerfMat(14, 14, 232), 2, 0);
    perf_shufflechannel(PerfMat(7, 7, 464), 2, 0);
    perf_shufflechannel(PerfMat(56, 56, 96), 3, 0);
    perf_shufflechannel(PerfMat(80, 80, 64), 4, 0);
    perf_shufflechannel(PerfMat(28, 28, 116), 2, 1);
    perf_shufflechannel(PerfMat(5, 3, 2, 18), 3, 1);
    perf_shufflechannel(PerfMat(40, 40, 116), 2, 0);
    perf_shufflechannel(PerfMat(20, 20, 232), 2, 0);
    perf_shufflechannel(PerfMat(10, 10, 464), 2, 0);
    perf_shufflechannel(PerfMat(1, 1, 4), 2, 1);
    perf_shufflechannel(PerfMat(1, 1, 1), 1, 0);
    return 0;
}
