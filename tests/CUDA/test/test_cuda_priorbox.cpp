// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_priorbox {

using namespace cuda_test;

extern const char layer[] = "PriorBox";

static int test_cuda_priorbox(int w, int h, int step, int center)
{
    ncnn::Mat minimum(1), maximum(1), ratios(2);
    minimum[0] = 12.f;
    maximum[0] = 24.f;
    ratios[0] = 2.f;
    ratios[1] = 3.f;
    ncnn::ParamDict pd;
    pd.set(0, minimum);
    pd.set(1, maximum);
    pd.set(2, ratios);
    pd.set(7, 1);
    pd.set(9, -233);
    pd.set(10, -233);
    pd.set(13, 0.5f);
    pd.set(14, step);
    pd.set(15, center);
    const std::vector<ncnn::Mat> inputs = {RandomMat(w, h, 1), RandomMat(96, 64, 1)};
    return test_layer(layer, pd, {}, inputs, 1, "step=%d center=%d", step, center);
}

static int test_cuda_priorbox_ratios(int count, bool flip, bool mxnet)
{
    ncnn::Mat minimum(1), ratios(count);
    minimum[0] = mxnet ? 0.25f : 12.f;
    for (int i = 0; i < count; i++)
        ratios[i] = 1.f + (float)i * 0.25f;

    ncnn::ParamDict pd;
    pd.set(0, minimum);
    pd.set(2, ratios);
    pd.set(7, (int)flip);
    pd.set(8, 1);
    pd.set(9, mxnet ? -233 : 128);
    pd.set(10, mxnet ? -233 : 96);
    pd.set(13, 0.5f);
    return test_layer(layer, pd, {}, RandomMat(13, 9, 1), "ratios=%d flip=%d clip=1 mxnet=%d", count, flip, mxnet);
}

static int test_cuda_priorbox_anchor_center()
{
    return 0
           || test_cuda_priorbox(7, 5, 0, 0)
           || test_cuda_priorbox(7, 5, 1, 0)
           || test_cuda_priorbox(9, 7, 1, 1)
           || test_cuda_priorbox(1, 1, 0, 0)
           || test_cuda_priorbox(80, 80, 0, 0)
           || test_cuda_priorbox_ratios(3, false, true)
           || test_cuda_priorbox_ratios(3, false, false)
           || test_cuda_priorbox_ratios(15, true, false)
           || test_cuda_priorbox_ratios(31, false, false)
           || test_cuda_priorbox_ratios(16, true, false);
}

int run()
{
    return test_cuda_priorbox_anchor_center();
}

} // namespace test_cuda_priorbox
#endif // NCNN_CUDA
