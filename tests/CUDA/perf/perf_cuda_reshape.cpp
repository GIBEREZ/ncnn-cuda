// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_reshape {

using namespace cuda_test;

extern const char layer[] = "Reshape";

static void perf_reshape(const ncnn::Mat& a, int w, int h, int c)
{
    ncnn::ParamDict pd;
    pd.set(0, w);
    pd.set(1, h);
    pd.set(2, c);

    std::vector<ncnn::Mat> weights;

    perf_layer(layer, pd, weights, a, "shape=[%d,%d,%d]", w, h, c);
}

int run()
{
    perf_reshape(make_input(ncnn::Mat(5, 7, 24)), 40, 21, 1);
    perf_reshape(make_input(ncnn::Mat(28, 28, 128)), 3584, 28, 1);
    perf_reshape(make_input(ncnn::Mat(840)), 20, 42, 1);
    return 0;
}

} // namespace perf_cuda_reshape
#endif // NCNN_CUDA
