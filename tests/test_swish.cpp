// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

static int test_swish(const ncnn::Mat& a, int flag = 0)
{
    ncnn::ParamDict pd;

    std::vector<ncnn::Mat> weights(0);

    int ret = test_layer("Swish", pd, weights, a, 0.001f, flag);
    if (ret != 0)
    {
        fprintf(stderr, "test_swish failed a.dims=%d a=(%d %d %d %d)\n", a.dims, a.w, a.h, a.d, a.c);
    }

    return ret;
}

static ncnn::Mat make_swish_extreme_mat()
{
    ncnn::Mat a(29, 17, 3);
    a.fill(0.25f);

    const float values[] = {
        -1000.f, 1000.f, -100.f, 100.f, -20.f, 20.f, -1.f, 1.f,
        -0.f, 0.f, -1e-30f, 1e-30f, -8.f, 8.f, -0.5f, 0.5f
    };

    float* ptr = a.channel(0);
    for (int i = 0; i < (int)(sizeof(values) / sizeof(values[0])); i++)
        ptr[i] = values[i];

    return a;
}

// cpu pack8/pack16 cases reuse the Vulkan pack4 path covered by the pack4 cases
// keep the 1d sizes for dispatch boundary coverage
static int test_swish_0()
{
    return 0
           || test_swish(RandomMat(5, 6, 7, 24), TEST_LAYER_DISABLE_GPU_TESTING)
           || test_swish(RandomMat(7, 8, 9, 12))
           || test_swish(RandomMat(3, 4, 5, 13));
}

static int test_swish_1()
{
    return 0
           || test_swish(RandomMat(5, 7, 24), TEST_LAYER_DISABLE_GPU_TESTING)
           || test_swish(RandomMat(7, 9, 12))
           || test_swish(RandomMat(3, 5, 13));
}

static int test_swish_2()
{
    return 0
           || test_swish(RandomMat(15, 24), TEST_LAYER_DISABLE_GPU_TESTING)
           || test_swish(RandomMat(17, 12))
           || test_swish(RandomMat(19, 15));
}

static int test_swish_3()
{
    return 0
           || test_swish(RandomMat(128))
           || test_swish(RandomMat(124))
           || test_swish(RandomMat(127));
}

static int test_swish_4()
{
    return 0
           || test_swish(RandomMat(80, 80, 64))
           || test_swish(RandomMat(40, 40, 128))
           || test_swish(RandomMat(20, 20, 256));
}

static int test_swish_5()
{
    return 0
           || test_swish(RandomMat(79, 79, 31))
           || test_swish(RandomMat(41, 43, 65))
           || test_swish(RandomMat(21, 23, 127));
}

static int test_swish_6()
{
    return test_swish(make_swish_extreme_mat());
}

int main()
{
    SRAND(7767517);

    return 0
           || test_swish_0()
           || test_swish_1()
           || test_swish_2()
           || test_swish_3()
           || test_swish_4()
           || test_swish_5()
           || test_swish_6();
}
