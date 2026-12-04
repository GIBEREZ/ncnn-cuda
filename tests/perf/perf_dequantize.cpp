// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static ncnn::Mat PerfIntMat(int w)
{
    ncnn::Mat m(w, (size_t)4u);
    int* ptr = m;
    for (int i = 0; i < m.total(); i++)
    {
        ptr[i] = (i * 37) % 511 - 255;
    }
    return m;
}

static ncnn::Mat PerfIntMat(int w, int h)
{
    ncnn::Mat m(w, h, (size_t)4u);
    int* ptr = m;
    for (int i = 0; i < m.total(); i++)
    {
        ptr[i] = (i * 37) % 511 - 255;
    }
    return m;
}

static ncnn::Mat PerfIntMat(int w, int h, int c)
{
    ncnn::Mat m(w, h, c, (size_t)4u);
    int* ptr = m;
    for (int i = 0; i < m.total(); i++)
    {
        ptr[i] = (i * 37) % 511 - 255;
    }
    return m;
}

static ncnn::Mat PerfIntMat(int w, int h, int d, int c)
{
    ncnn::Mat m(w, h, d, c, (size_t)4u);
    int* ptr = m;
    for (int i = 0; i < m.total(); i++)
    {
        ptr[i] = (i * 37) % 511 - 255;
    }
    return m;
}

static ncnn::Mat PerfScaleData(int size)
{
    ncnn::Mat m(size);
    float* ptr = m;
    for (int i = 0; i < size; i++)
    {
        ptr[i] = size == 1 ? 0.015625f : 0.00390625f * (i + 1);
    }
    return m;
}

static ncnn::Mat PerfBiasData(int size)
{
    ncnn::Mat m(size);
    float* ptr = m;
    for (int i = 0; i < size; i++)
    {
        ptr[i] = size == 1 ? -0.125f : 0.0625f * (i - size / 2);
    }
    return m;
}

static void perf_dequantize(const ncnn::Mat& a, int scale_data_size, int bias_data_size)
{
    ncnn::ParamDict pd;
    pd.set(0, scale_data_size);
    pd.set(1, bias_data_size);

    std::vector<ncnn::Mat> weights(bias_data_size ? 2 : 1);
    weights[0] = PerfScaleData(scale_data_size);
    if (bias_data_size)
        weights[1] = PerfBiasData(bias_data_size);

    perf_layer("Dequantize", pd, weights, a, "scale=%d bias=%d", scale_data_size, bias_data_size);
}

int main()
{
    perf_dequantize(PerfIntMat(56, 56, 64), 1, 1);
    perf_dequantize(PerfIntMat(28, 28, 128), 128, 128);
    perf_dequantize(PerfIntMat(112, 112, 32), 32, 1);
    perf_dequantize(PerfIntMat(224, 224, 3), 1, 0);
    perf_dequantize(PerfIntMat(7, 7, 512), 1, 512);
    perf_dequantize(PerfIntMat(15, 15, 8, 32), 32, 32);
    perf_dequantize(PerfIntMat(4096), 1, 1);
    perf_dequantize(PerfIntMat(1024, 64), 64, 64);

    return 0;
}
