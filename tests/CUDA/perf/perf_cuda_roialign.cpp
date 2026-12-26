// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_roialign {

using namespace cuda_test;

extern const char layer[] = "ROIAlign";

static void perf_roialign(const ncnn::Mat& a, int pooled, int samples, int aligned, int version)
{
    ncnn::ParamDict pd;
    pd.set(0, pooled);
    pd.set(1, pooled);
    pd.set(2, 1.f);
    pd.set(3, samples);
    pd.set(4, aligned);
    pd.set(5, version);

    ncnn::Mat roi(4);
    roi[0] = 0.5f;
    roi[1] = 1.25f;
    roi[2] = a.w - 1.5f;
    roi[3] = a.h - 1.5f;
    perf_layer(layer, pd, {}, {a, roi}, 1, "pooled=%d samples=%d aligned=%d version=%d",
                      pooled, samples, aligned, version);
}

int run()
{
    perf_roialign(RandomMat(56, 56, 128), 7, 2, 1, 1);
    perf_roialign(RandomMat(112, 112, 64), 14, 0, 0, 0);

    return 0;
}

} // namespace perf_cuda_roialign
#endif // NCNN_CUDA
