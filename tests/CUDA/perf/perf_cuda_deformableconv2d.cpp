// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_deformableconv2d {

using namespace cuda_test;

extern const char layer[] = "DeformableConv2D";

static void perf_deformableconv2d(const ncnn::Mat& input, int outputs, int kw, int kh, int stride, int dilation,
                                   int left, int right, int top, int bottom, int bias, int activation, bool mask, bool boundary = false)
{
    const int taps = kw * kh;
    const int outw = (input.w + left + right - 1 - (kw - 1) * dilation) / stride + 1;
    const int outh = (input.h + top + bottom - kh) / stride + 1;
    const int count = outputs * input.c * taps;
    ncnn::ParamDict pd;
    pd.set(0, outputs);
    pd.set(1, kw);
    pd.set(11, kh);
    pd.set(2, dilation);
    pd.set(12, 1);
    pd.set(3, stride);
    pd.set(4, left);
    pd.set(15, right);
    pd.set(14, top);
    pd.set(16, bottom);
    pd.set(5, bias);
    pd.set(6, count);
    pd.set(9, activation);
    ncnn::Mat params(2);
    params[0] = activation == 3 ? -0.25f : 0.125f;
    params[1] = 0.5f;
    pd.set(10, params);

    auto model = make_linear_weights(count, outputs, outputs);
    if (!bias)
        model.resize(1);
    ncnn::Mat offsets = RandomMat(outw, outh, 2 * taps);
    if (boundary)
    {
        const float delta[] = {-1.f, -0.75f, 0.f, 0.25f, 1.f, 1.5f};
        for (int q = 0; q < offsets.c; ++q)
        {
            float* data = offsets.channel(q);
            for (int i = 0; i < outw * outh; ++i)
                data[i] = delta[(i + q) % 6];
        }
    }
    std::vector<ncnn::Mat> inputs = {input, offsets};
    if (mask)
        inputs.push_back(RandomMat(outw, outh, taps));
    perf_layer(layer, pd, model, inputs, 1,
               "out=%d kernel=%dx%d stride=%d dilation=%dx1 pad=%d,%d,%d,%d bias=%d act=%d mask=%d boundary=%d",
               outputs, kw, kh, stride, dilation, left, right, top, bottom, bias, activation, (int)mask, (int)boundary);
}

int run()
{
    perf_deformableconv2d(RandomMat(32, 32, 16), 16, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, true);
    perf_deformableconv2d(RandomMat(43, 31, 8), 12, 3, 3, 2, 1, 1, 1, 1, 1, 0, 0, false);
    perf_deformableconv2d(RandomMat(19, 17, 6), 7, 3, 2, 1, 2, 2, 1, 1, 0, 1, 2, true);
    perf_deformableconv2d(RandomMat(64, 48, 8), 16, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, false);
    perf_deformableconv2d(RandomMat(64, 48, 16), 32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, true);
    return 0;
}

} // namespace perf_cuda_deformableconv2d
#endif // NCNN_CUDA
