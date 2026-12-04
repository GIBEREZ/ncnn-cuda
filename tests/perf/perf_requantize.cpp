// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static ncnn::Mat perf_int32_mat(int w)
{
    ncnn::Mat m(w);
    int* p = m;
    for (int i = 0; i < w; i++)
        p[i] = i % 2048 - 1024;
    return m;
}

static ncnn::Mat perf_int32_mat(int w, int h)
{
    ncnn::Mat m(w, h);
    int* p = m;
    for (size_t i = 0; i < m.total(); i++)
        p[i] = (i * 13) % 2048 - 1024;
    return m;
}

static ncnn::Mat perf_int32_mat(int w, int h, int c)
{
    ncnn::Mat m(w, h, c);
    int* p = m;
    for (size_t i = 0; i < m.total(); i++)
        p[i] = (i * 17) % 2048 - 1024;
    return m;
}

static ncnn::Mat perf_int32_mat(int w, int h, int d, int c)
{
    ncnn::Mat m(w, h, d, c);
    int* p = m;
    for (size_t i = 0; i < m.total(); i++)
        p[i] = (i * 19) % 2048 - 1024;
    return m;
}

static ncnn::Mat perf_parameter(int count, float base, float step)
{
    ncnn::Mat m(count);
    for (int i = 0; i < count; i++)
        m[i] = base + step * i;
    return m;
}

static void perf_requantize(const ncnn::Mat& a, int segments,
                            int activation_type, float alpha, float beta)
{
    ncnn::ParamDict pd;
    pd.set(0, segments);
    pd.set(1, segments);
    pd.set(2, segments);
    pd.set(3, activation_type);

    if (activation_type == 2 || activation_type == 3 || activation_type == 6)
    {
        ncnn::Mat activation_params(2);
        activation_params[0] = alpha;
        activation_params[1] = beta;
        pd.set(4, activation_params);
    }

    std::vector<ncnn::Mat> weights(3);
    weights[0] = perf_parameter(segments, 0.000125f, 0.000015625f);
    weights[1] = perf_parameter(segments, 8.f, 0.5f);
    weights[2] = perf_parameter(segments, -3.f, 1.f);

    perf_layer("Requantize", pd, weights, a, "scale_in_size=%d scale_out_size=%d bias_size=%d activation_type=%d",
               segments, segments, segments, activation_type);
}

int main()
{
    perf_requantize(perf_int32_mat(1048576), 1, 0, 0.f, 0.f);
    perf_requantize(perf_int32_mat(512, 256), 256, 0, 0.f, 0.f);
    perf_requantize(perf_int32_mat(56, 56, 64), 64, 1, 0.f, 0.f);
    perf_requantize(perf_int32_mat(28, 28, 128), 128, 2, 0.25f, 0.f);
    perf_requantize(perf_int32_mat(14, 14, 256), 256, 3, -4.f, 4.f);
    perf_requantize(perf_int32_mat(7, 7, 512), 512, 4, 0.f, 0.f);
    perf_requantize(perf_int32_mat(112, 112, 32), 32, 5, 0.f, 0.f);
    perf_requantize(perf_int32_mat(14, 14, 4, 64), 64, 6, 0.2f, 0.5f);
    return 0;
}
