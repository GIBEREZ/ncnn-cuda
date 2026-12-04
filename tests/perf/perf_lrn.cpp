// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_lrn(int w, int h, int c, int region_type, int local_size,
                     float alpha, float beta, float bias)
{
    ncnn::ParamDict pd;
    pd.set(0, region_type);
    pd.set(1, local_size);
    pd.set(2, alpha);
    pd.set(3, beta);
    pd.set(4, bias);

    std::vector<ncnn::Mat> weights;
    perf_layer("LRN", pd, weights, PerfMat(w, h, c),
               "region=%d size=%d alpha=%.6g beta=%.4g bias=%.4g",
               region_type, local_size, alpha, beta, bias);
}

int main()
{
    perf_lrn(224, 224, 3, 0, 5, 0.0001f, 0.75f, 2.f);
    perf_lrn(112, 112, 32, 0, 5, 0.0001f, 0.75f, 2.f);
    perf_lrn(56, 56, 64, 0, 5, 0.0001f, 0.75f, 2.f);
    perf_lrn(28, 28, 128, 0, 5, 0.0001f, 0.75f, 2.f);
    perf_lrn(14, 14, 256, 0, 5, 0.0001f, 0.75f, 2.f);

    perf_lrn(56, 56, 64, 1, 3, 0.0001f, 0.75f, 2.f);
    perf_lrn(28, 28, 128, 1, 3, 0.0001f, 0.75f, 2.f);

    return 0;
}
