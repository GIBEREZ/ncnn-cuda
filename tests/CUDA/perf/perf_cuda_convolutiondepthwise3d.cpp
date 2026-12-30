// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_convolutiondepthwise3d {

using namespace cuda_test;

extern const char layer[] = "ConvolutionDepthWise3D";

static void perf_convolutiondepthwise3d(const ncnn::Mat& input, int outputs, int groups, int k, int stride, int pad,
                               int bias, int activation, int dilation = 1, bool asymmetric = false, float fill = 0.f)
{
    const int kh = asymmetric ? 2 : k;
    const int kd = asymmetric ? 1 : k;
    const int count = outputs * (input.c / groups) * k * kh * kd;
    ncnn::ParamDict pd;
    pd.set(0, outputs);
    pd.set(1, k);
    pd.set(11, kh);
    pd.set(21, kd);
    pd.set(2, dilation);
    pd.set(3, stride);
    pd.set(4, pad);
    pd.set(5, bias);
    pd.set(6, count);
    pd.set(7, groups);
    pd.set(9, activation);
    ncnn::Mat params(2);
    params[0] = activation == 3 ? -0.375f : 0.125f;
    params[1] = 0.5f;
    pd.set(10, params);
    pd.set(18, fill);
    if (asymmetric)
    {
        pd.set(12, 1);
        pd.set(22, 2);
        pd.set(13, 1);
        pd.set(23, 2);
        pd.set(15, 2);
        pd.set(14, 1);
        pd.set(16, 0);
        pd.set(24, 0);
        pd.set(17, 1);
    }

    auto model = make_linear_weights(count, outputs, groups);
    if (!bias)
        model.resize(1);
    perf_layer(layer, pd, model, input,
               "out=%d groups=%d kernel=%dx%dx%d stride=%d dilation=%d pad=%d asymmetric=%d fill=%.2f bias=%d act=%d",
               outputs, groups, k, kh, kd, stride, dilation, pad, (int)asymmetric, fill, bias, activation);
}

int run()
{
    perf_convolutiondepthwise3d(RandomMat(17, 15, 7, 8), 8, 8, 3, 1, 1, 1, 1);
    perf_convolutiondepthwise3d(RandomMat(24, 24, 8, 16), 16, 4, 3, 2, 1, 1, 0);
    perf_convolutiondepthwise3d(RandomMat(11, 9, 5, 6), 9, 3, 3, 2, 1, 0, 2, 2, true, -0.25f);
    perf_convolutiondepthwise3d(RandomMat(32, 24, 12, 16), 16, 16, 1, 1, 0, 1, 0);
    perf_convolutiondepthwise3d(RandomMat(48, 40, 16, 16), 16, 16, 3, 1, 1, 1, 1);
    return 0;
}

} // namespace perf_cuda_convolutiondepthwise3d
#endif // NCNN_CUDA
