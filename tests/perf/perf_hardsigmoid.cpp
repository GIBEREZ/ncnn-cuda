// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_hardsigmoid(const ncnn::Mat& a, float alpha, float beta)
{
    ncnn::ParamDict pd;
    pd.set(0, alpha);
    pd.set(1, beta);

    std::vector<ncnn::Mat> weights(0);

    perf_layer("HardSigmoid", pd, weights, a, "alpha=%.6f beta=%.6f", alpha, beta);
}

int main()
{
    perf_hardsigmoid(PerfMat(56, 56, 64), 0.2f, 0.5f);
    perf_hardsigmoid(PerfMat(28, 28, 128), 0.2f, 0.5f);
    perf_hardsigmoid(PerfMat(14, 14, 256), 0.2f, 0.5f);
    perf_hardsigmoid(PerfMat(7, 7, 512), 0.2f, 0.5f);
    perf_hardsigmoid(PerfMat(112, 112, 32), 0.2f, 0.5f);
    perf_hardsigmoid(PerfMat(224, 224, 3), 0.2f, 0.5f);
    perf_hardsigmoid(PerfMat(100000), 0.2f, 0.5f);
    perf_hardsigmoid(PerfMat(14, 14, 64), 1.f / 6.f, 0.5f);
    perf_hardsigmoid(PerfMat(14, 14, 4, 64), 0.2f, 0.5f);

    return 0;
}
