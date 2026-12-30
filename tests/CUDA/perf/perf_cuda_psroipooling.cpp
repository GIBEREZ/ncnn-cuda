// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_psroipooling {

using namespace cuda_test;

extern const char layer[] = "PSROIPooling";

static void perf_psroipooling(int w, int h, int channels, int pw, int ph, float scale, float x0, float y0, float x1, float y1)
{
    ncnn::ParamDict pd;
    pd.set(0, pw);
    pd.set(1, ph);
    pd.set(2, scale);
    pd.set(3, channels);

    ncnn::Mat roi(4);
    roi[0] = x0;
    roi[1] = y0;
    roi[2] = x1;
    roi[3] = y1;
    ncnn::Mat features = RandomMat(w, h, channels * pw * ph);
    perf_layer(layer, pd, {}, {features, roi}, 1, "pooled=%dx%d scale=%g roi=[%g,%g,%g,%g]",
               pw, ph, scale, x0, y0, x1, y1);
}

int run()
{
    perf_psroipooling(56, 56, 21, 7, 7, 0.0625f, 13.5f, 28.f, 755.f, 811.f);
    perf_psroipooling(81, 47, 8, 5, 3, 0.5f, -3.f, 5.f, 163.f, 95.f);
    perf_psroipooling(112, 112, 128, 1, 1, 1.f, 0.f, 0.f, 111.f, 111.f);
    return 0;
}

} // namespace perf_cuda_psroipooling
#endif // NCNN_CUDA
