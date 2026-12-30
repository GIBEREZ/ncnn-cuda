// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_deconvolutiondepthwise1d {

using namespace cuda_test;

extern const char layer[] = "DeconvolutionDepthWise1D";

static void perf_deconvolutiondepthwise1d(const ncnn::Mat& input, int outputs, int groups, int k, int stride, int pad,
                                        int bias, int activation, bool dynamic, int dilation = 1, int extra = 0, int target = 0)
{
    const int count = outputs * (input.h / groups) * k;
    ncnn::ParamDict pd;
    pd.set(0, dynamic ? 0 : outputs);
    pd.set(1, dynamic ? 0 : k);
    pd.set(2, dilation);
    pd.set(3, stride);
    pd.set(4, pad);
    if (pad > 1)
        pd.set(15, pad - 1);
    pd.set(5, bias);
    pd.set(6, dynamic ? 0 : count);
    pd.set(7, groups);
    pd.set(9, activation);
    ncnn::Mat params(2);
    params[0] = activation == 3 ? -0.375f : 0.125f;
    params[1] = 0.5f;
    pd.set(10, params);
    pd.set(18, extra);
    pd.set(20, target);
    pd.set(28, (int)dynamic);

    if (dynamic)
    {
        std::vector<ncnn::Mat> inputs = {input, RandomMat(k, outputs / groups, input.h)};
        if (bias)
            inputs.push_back(RandomMat(outputs));
        perf_layer(layer, pd, {}, inputs, 1, "dynamic groups=%d stride=%d dilation=%d pad=%d extra=%d target=%d act=%d",
                   groups, stride, dilation, pad, extra, target, activation);
        return;
    }

    auto model = make_linear_weights(count, outputs, groups);
    if (!bias)
        model.resize(1);
    perf_layer(layer, pd, model, input, "out=%d groups=%d k=%d stride=%d dilation=%d pad=%d extra=%d target=%d bias=%d act=%d",
               outputs, groups, k, stride, dilation, pad, extra, target, bias, activation);
}

int run()
{
    perf_deconvolutiondepthwise1d(RandomMat(2048, 64), 64, 64, 3, 1, 1, 1, 1, false);
    perf_deconvolutiondepthwise1d(RandomMat(1025, 48), 48, 6, 4, 2, 1, 1, 0, false, 1, 1);
    perf_deconvolutiondepthwise1d(RandomMat(511, 32), 48, 8, 5, 2, 2, 1, 2, true, 2, 1);
    perf_deconvolutiondepthwise1d(RandomMat(2049, 32), 32, 32, 3, 2, -233, 0, 0, true, 1, 1, 4098);
    perf_deconvolutiondepthwise1d(RandomMat(2048, 32), 32, 32, 7, 3, 2, 1, 0, false, 2);
    // Broader rows exercise alignment, phase, filter layout and channel reuse.
    perf_deconvolutiondepthwise1d(RandomMat(19201, 64), 64, 64, 3, 2, -234, 1, 2, true, 1, 1, 38402);
    perf_deconvolutiondepthwise1d(RandomMat(8193, 96), 96, 96, 3, 2, 0, 0, 0, false, 1, 1);
    perf_deconvolutiondepthwise1d(RandomMat(4095, 96), 96, 96, 5, 2, 2, 1, 1, true, 1, 0);
    perf_deconvolutiondepthwise1d(RandomMat(4096, 64), 64, 64, 15, 1, 7, 0, 0, false);
    perf_deconvolutiondepthwise1d(RandomMat(2049, 48), 48, 48, 9, 4, 2, 0, 2, true, 3, 2);
    perf_deconvolutiondepthwise1d(RandomMat(4096, 64), 64, 4, 8, 2, 3, 1, 1, false);
    perf_deconvolutiondepthwise1d(RandomMat(2047, 96), 128, 8, 5, 1, 2, 1, 2, true);
    perf_deconvolutiondepthwise1d(RandomMat(1031, 45), 75, 15, 7, 3, 2, 1, 0, true, 2);
    perf_deconvolutiondepthwise1d(RandomMat(257, 64), 96, 4, 4, 2, 1, 1, 0, true);
    perf_deconvolutiondepthwise1d(RandomMat(25, 128), 256, 32, 5, 1, 2, 1, 1, false);
    return 0;
}

} // namespace perf_cuda_deconvolutiondepthwise1d
#endif // NCNN_CUDA
