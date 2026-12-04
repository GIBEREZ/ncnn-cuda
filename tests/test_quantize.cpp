// Copyright 2021 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

static bool near_round(float v)
{
    float vv = fabs(v - (int)v);

    return vv > 0.45f && vv < 0.55f;
}

static float RandomQuantizeValue(float scale)
{
    float hscale = ncnn::float16_to_float32(ncnn::float32_to_float16(scale));
    float bscale = ncnn::bfloat16_to_float32(ncnn::float32_to_bfloat16(scale));

    float v = RandomFloat();

    float hv = ncnn::float16_to_float32(ncnn::float32_to_float16(v));
    float bv = ncnn::bfloat16_to_float32(ncnn::float32_to_bfloat16(v));

    float v0 = v * scale;
    float hv0 = hv * hscale;
    float hhv0 = ncnn::float16_to_float32(ncnn::float32_to_float16(hv0));
    float bv0 = bv * bscale;

    while (near_round(v0) || near_round(hv0) || near_round(hhv0) || near_round(bv0))
    {
        v = RandomFloat();

        hv = ncnn::float16_to_float32(ncnn::float32_to_float16(v));
        bv = ncnn::bfloat16_to_float32(ncnn::float32_to_bfloat16(v));

        v0 = v * scale;
        hv0 = hv * hscale;
        hhv0 = ncnn::float16_to_float32(ncnn::float32_to_float16(hv0));
        bv0 = bv * bscale;
    }

    return v;
}

static void RandomizeQuantize(ncnn::Mat& m, const ncnn::Mat& scale_data)
{
    if (m.dims == 1)
    {
        float* p = m;
        const float scale = scale_data[0];

        for (int i = 0; i < m.w; i++)
        {
            p[i] = RandomQuantizeValue(scale);
        }
    }

    if (m.dims == 2)
    {
        for (int i = 0; i < m.h; i++)
        {
            float* p = m.row(i);
            const float scale = scale_data.w == 1 ? scale_data[0] : scale_data[i];

            for (int j = 0; j < m.w; j++)
            {
                p[j] = RandomQuantizeValue(scale);
            }
        }
    }

    if (m.dims == 3)
    {
        for (int q = 0; q < m.c; q++)
        {
            float* p = m.channel(q);
            const float scale = scale_data.w == 1 ? scale_data[0] : scale_data[q];

            for (int i = 0; i < m.w * m.h; i++)
            {
                p[i] = RandomQuantizeValue(scale);
            }
        }
    }

    if (m.dims == 4)
    {
        for (int q = 0; q < m.c; q++)
        {
            float* p = m.channel(q);
            const float scale = scale_data.w == 1 ? scale_data[0] : scale_data[q];

            for (int i = 0; i < m.w * m.h * m.d; i++)
            {
                p[i] = RandomQuantizeValue(scale);
            }
        }
    }
}

static int test_quantize(ncnn::Mat a, float scale_low, float scale_high, int flag = 0)
{
    ncnn::Mat scale_data;
    if (scale_low == scale_high)
    {
        scale_data.create(1);
        scale_data[0] = scale_low;
    }
    else
    {
        if (a.dims == 1) scale_data.create(1);
        if (a.dims == 2) scale_data.create(a.h);
        if (a.dims == 3) scale_data.create(a.c);
        if (a.dims == 4) scale_data.create(a.c);
        Randomize(scale_data, scale_low, scale_high);
    }

    RandomizeQuantize(a, scale_data);

    ncnn::ParamDict pd;
    pd.set(0, scale_data.w);

    std::vector<ncnn::Mat> weights(1);
    weights[0] = scale_data;

    int ret = test_layer("Quantize", pd, weights, a, 0.001, flag);
    if (ret != 0)
    {
        fprintf(stderr, "test_quantize failed a.dims=%d a=(%d %d %d %d) scale_low=%f scale_high=%f\n", a.dims, a.w, a.h, a.d, a.c, scale_low, scale_high);
    }

    return ret;
}

static int test_quantize_values(const ncnn::Mat& a, const ncnn::Mat& scale_data, const char* description)
{
    ncnn::ParamDict pd;
    pd.set(0, scale_data.w);

    std::vector<ncnn::Mat> weights(1);
    weights[0] = scale_data;

    int ret = test_layer("Quantize", pd, weights, a, 0.001);
    if (ret != 0)
    {
        fprintf(stderr, "test_quantize_values failed a.dims=%d a=(%d %d %d %d) case=%s\n", a.dims, a.w, a.h, a.d, a.c, description);
    }

    return ret;
}

static int test_quantize_boundary_and_rounding()
{
    static const float boundary_values[] = {
        -1000.f, -128.f, -127.5f, -127.49f, -126.5f, -1.5f, -0.5f,
        0.f, 0.5f, 1.5f, 126.5f, 127.49f, 127.5f, 128.f, 1000.f
    };

    ncnn::Mat scale_1d(1);
    scale_1d[0] = 1.f;

    ncnn::Mat a1(22);
    for (int i = 0; i < a1.w; i++)
        a1[i] = boundary_values[i % (sizeof(boundary_values) / sizeof(boundary_values[0]))];
    if (test_quantize_values(a1, scale_1d, "1d-boundary-rounding"))
        return -1;

    ncnn::Mat scale_2d(3);
    scale_2d[0] = -2.f;
    scale_2d[1] = 0.5f;
    scale_2d[2] = 1.f;

    ncnn::Mat a2(7, 3);
    for (int y = 0; y < a2.h; y++)
    {
        float* ptr = a2.row(y);
        const float scale = scale_2d[y];
        for (int x = 0; x < a2.w; x++)
            ptr[x] = boundary_values[(x + y * a2.w) % (sizeof(boundary_values) / sizeof(boundary_values[0]))] / scale;
    }
    if (test_quantize_values(a2, scale_2d, "2d-row-scale"))
        return -1;

    ncnn::Mat scale_3d(4);
    scale_3d[0] = -1.f;
    scale_3d[1] = 0.5f;
    scale_3d[2] = 2.f;
    scale_3d[3] = -0.25f;

    ncnn::Mat a3(7, 3, 4);
    for (int q = 0; q < a3.c; q++)
    {
        float* ptr = a3.channel(q);
        const float scale = scale_3d[q];
        for (int i = 0; i < a3.w * a3.h; i++)
            ptr[i] = boundary_values[(i + q * a3.w) % (sizeof(boundary_values) / sizeof(boundary_values[0]))] / scale;
    }
    if (test_quantize_values(a3, scale_3d, "3d-channel-scale"))
        return -1;

    ncnn::Mat scale_4d(4);
    scale_4d[0] = 4.f;
    scale_4d[1] = -0.5f;
    scale_4d[2] = 1.5f;
    scale_4d[3] = -3.f;

    ncnn::Mat a4(5, 3, 2, 4);
    for (int q = 0; q < a4.c; q++)
    {
        for (int z = 0; z < a4.d; z++)
        {
            float* ptr = a4.channel(q).depth(z);
            const float scale = scale_4d[q];
            for (int i = 0; i < a4.w * a4.h; i++)
                ptr[i] = boundary_values[(i + z * a4.w + q) % (sizeof(boundary_values) / sizeof(boundary_values[0]))] / scale;
        }
    }
    if (test_quantize_values(a4, scale_4d, "4d-channel-scale"))
        return -1;

    return 0;
}

static int test_quantize_0()
{
    return 0
           || test_quantize(RandomMat(5, 7, 24), 100.f, 100.f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_quantize(RandomMat(5, 7, 24), 120.f, 140.f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_quantize(RandomMat(7, 9, 12), 100.f, 100.f)
           || test_quantize(RandomMat(7, 9, 12), 120.f, 140.f)
           || test_quantize(RandomMat(3, 5, 13), 100.f, 100.f)
           || test_quantize(RandomMat(3, 5, 13), 120.f, 140.f)
           || test_quantize(RandomMat(3, 3, 256), 100.f, 100.f)
           || test_quantize(RandomMat(3, 3, 256), 120.f, 140.f)
           || test_quantize(RandomMat(3, 3, 255), 100.f, 100.f)
           || test_quantize(RandomMat(3, 3, 255), 120.f, 140.f);
}

static int test_quantize_1()
{
    return 0
           || test_quantize(RandomMat(15, 24), 100.f, 100.f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_quantize(RandomMat(15, 24), 120.f, 140.f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_quantize(RandomMat(17, 12), 100.f, 100.f)
           || test_quantize(RandomMat(17, 12), 120.f, 140.f)
           || test_quantize(RandomMat(19, 15), 100.f, 100.f)
           || test_quantize(RandomMat(19, 15), 120.f, 140.f)
           || test_quantize(RandomMat(15, 256), 100.f, 100.f)
           || test_quantize(RandomMat(15, 256), 120.f, 140.f)
           || test_quantize(RandomMat(15, 255), 100.f, 100.f)
           || test_quantize(RandomMat(15, 255), 120.f, 140.f);
}

static int test_quantize_2()
{
    return 0
           || test_quantize(RandomMat(128), 100.f, 100.f)
           || test_quantize(RandomMat(128), 120.f, 140.f)
           || test_quantize(RandomMat(124), 100.f, 100.f)
           || test_quantize(RandomMat(124), 120.f, 140.f)
           || test_quantize(RandomMat(127), 100.f, 100.f)
           || test_quantize(RandomMat(127), 120.f, 140.f)
           || test_quantize(RandomMat(256), 100.f, 100.f)
           || test_quantize(RandomMat(256), 120.f, 140.f)
           || test_quantize(RandomMat(255), 100.f, 100.f)
           || test_quantize(RandomMat(255), 120.f, 140.f);
}

static int test_quantize_3()
{
    return 0
           || test_quantize(RandomMat(5, 3, 2, 24), 100.f, 100.f)
           || test_quantize(RandomMat(5, 3, 2, 24), 120.f, 140.f)
           || test_quantize(RandomMat(3, 5, 3, 13), 100.f, 100.f)
           || test_quantize(RandomMat(3, 5, 3, 13), 120.f, 140.f);
}

int main()
{
    SRAND(7767517);

    return 0
           || test_quantize_boundary_and_rounding()
           || test_quantize_3()
           || test_quantize_0()
           || test_quantize_1()
           || test_quantize_2();
}
