// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_interp {

using namespace cuda_test;

extern const char layer[] = "Interp";

static void perf_interp(const ncnn::Mat& a, int resize_type, float height_scale, float width_scale)
{
    ncnn::ParamDict pd;
    pd.set(0, resize_type);
    pd.set(1, height_scale);
    pd.set(2, width_scale);
    pd.set(3, 0);
    pd.set(4, 0);

    std::vector<ncnn::Mat> weights;

    perf_layer(layer, pd, weights, a, "type=%d height_scale=%.2f width_scale=%.2f",
               resize_type, height_scale, width_scale);
}

int run()
{
    perf_interp(make_input(ncnn::Mat(56, 56, 64)), 1, 2.f, 2.f);
    perf_interp(make_input(ncnn::Mat(28, 28, 128)), 2, 2.f, 2.f);
    perf_interp(make_input(ncnn::Mat(56, 56, 64)), 3, 0.5f, 0.5f);
    perf_interp(make_input(ncnn::Mat(14, 14, 256)), 3, 2.f, 2.f);
    return 0;
}

} // namespace perf_cuda_interp
#endif // NCNN_CUDA
