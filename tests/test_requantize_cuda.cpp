// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#if NCNN_CUDA

static ncnn::Mat make_int32_input(int w)
{
    ncnn::Mat a(w);
    int* p = a;
    for (int i = 0; i < w; i++)
        p[i] = ((i * 37 + 11) % 4093) - 2046;
    return a;
}

static ncnn::Mat make_int32_input(int w, int h)
{
    ncnn::Mat a(w, h);
    int* p = a;
    for (size_t i = 0; i < a.total(); i++)
        p[i] = ((i * 53 + 7) % 4091) - 2045;
    return a;
}

static ncnn::Mat make_int32_input(int w, int h, int c)
{
    ncnn::Mat a(w, h, c);
    int* p = a;
    for (size_t i = 0; i < a.total(); i++)
        p[i] = ((i * 67 + 5) % 4087) - 2043;
    return a;
}

static ncnn::Mat make_int32_input(int w, int h, int d, int c)
{
    ncnn::Mat a(w, h, d, c);
    int* p = a;
    for (size_t i = 0; i < a.total(); i++)
        p[i] = ((i * 79 + 3) % 4079) - 2039;
    return a;
}

static ncnn::Mat make_parameter_data(int count, float base, float step)
{
    ncnn::Mat m(count);
    for (int i = 0; i < count; i++)
        m[i] = base + step * i;
    return m;
}

static int test_requantize_cuda_case(const char* name, const ncnn::Mat& a,
                                     int scale_in_size, int scale_out_size, int bias_size,
                                     int activation_type, float alpha, float beta)
{
    ncnn::ParamDict pd;
    pd.set(0, scale_in_size);
    pd.set(1, scale_out_size);
    pd.set(2, bias_size);
    pd.set(3, activation_type);

    if (activation_type != 0 && activation_type != 1)
    {
        ncnn::Mat activation_params(2);
        activation_params[0] = alpha;
        activation_params[1] = beta;
        pd.set(4, activation_params);
    }

    std::vector<ncnn::Mat> weights(bias_size ? 3 : 2);
    weights[0] = make_parameter_data(scale_in_size, 0.00025f, 0.000125f);
    weights[1] = make_parameter_data(scale_out_size, 12.f, 3.f);
    if (bias_size)
        weights[2] = make_parameter_data(bias_size, -2.5f, 1.25f);

    int ret = test_layer("Requantize", pd, weights, a, 0.001f, TEST_LAYER_DISABLE_AUTO_INPUT_CASTING);
    if (ret != 0)
    {
        fprintf(stderr, "test_requantize_cuda_case failed name=%s dims=%d shape=(%d %d %d %d) "
                "scale_in_size=%d scale_out_size=%d bias_size=%d activation_type=%d\n",
                name, a.dims, a.w, a.h, a.d, a.c,
                scale_in_size, scale_out_size, bias_size, activation_type);
    }
    return ret;
}

static int test_requantize_cuda_fixed_input(const char* name, const ncnn::Mat& a,
                                            float scale_in, float scale_out, float bias,
                                            int activation_type, float alpha, float beta)
{
    ncnn::ParamDict pd;
    pd.set(0, 1);
    pd.set(1, 1);
    pd.set(2, bias != 0.f ? 1 : 0);
    pd.set(3, activation_type);

    if (activation_type != 0 && activation_type != 1)
    {
        ncnn::Mat activation_params(2);
        activation_params[0] = alpha;
        activation_params[1] = beta;
        pd.set(4, activation_params);
    }

    std::vector<ncnn::Mat> weights(bias != 0.f ? 3 : 2);
    weights[0].create(1);
    weights[0][0] = scale_in;
    weights[1].create(1);
    weights[1][0] = scale_out;
    if (bias != 0.f)
    {
        weights[2].create(1);
        weights[2][0] = bias;
    }

    int ret = test_layer("Requantize", pd, weights, a, 0.001f, TEST_LAYER_DISABLE_AUTO_INPUT_CASTING);
    if (ret != 0)
    {
        fprintf(stderr, "test_requantize_cuda_fixed_input failed name=%s dims=%d shape=(%d %d %d %d)\n",
                name, a.dims, a.w, a.h, a.d, a.c);
    }
    return ret;
}

static int test_requantize_cuda_rounding_saturation()
{
    ncnn::Mat rounding(7);
    int* rounding_ptr = rounding;
    rounding_ptr[0] = -3;
    rounding_ptr[1] = -2;
    rounding_ptr[2] = -1;
    rounding_ptr[3] = 0;
    rounding_ptr[4] = 1;
    rounding_ptr[5] = 2;
    rounding_ptr[6] = 3;

    ncnn::Mat saturation(7);
    int* saturation_ptr = saturation;
    saturation_ptr[0] = -1000000;
    saturation_ptr[1] = -1000;
    saturation_ptr[2] = -128;
    saturation_ptr[3] = 0;
    saturation_ptr[4] = 127;
    saturation_ptr[5] = 128;
    saturation_ptr[6] = 1000000;

    return 0
           || test_requantize_cuda_fixed_input("round-half-away-from-zero", rounding, 1.f, 0.5f, 0.f, 0, 0.f, 0.f)
           || test_requantize_cuda_fixed_input("bias-before-activation", rounding, 0.5f, 2.f, 2.5f, 0, 0.f, 0.f)
           || test_requantize_cuda_fixed_input("saturate-int8", saturation, 1.f, 1.f, 0.f, 0, 0.f, 0.f)
           || test_requantize_cuda_fixed_input("saturate-int8-scaled", saturation, 1.f, 20.f, 0.f, 0, 0.f, 0.f);
}

static int test_requantize_cuda_activations()
{
    ncnn::Mat a(7);
    int* p = a;
    p[0] = -20;
    p[1] = -10;
    p[2] = -4;
    p[3] = 0;
    p[4] = 4;
    p[5] = 10;
    p[6] = 20;

    return 0
           || test_requantize_cuda_fixed_input("activation-none", a, 0.25f, 10.f, 0.f, 0, 0.f, 0.f)
           || test_requantize_cuda_fixed_input("activation-relu", a, 0.25f, 10.f, 0.f, 1, 0.f, 0.f)
           || test_requantize_cuda_fixed_input("activation-leakyrelu", a, 0.25f, 10.f, 0.f, 2, 0.5f, 0.f)
           || test_requantize_cuda_fixed_input("activation-clip", a, 0.25f, 10.f, 0.f, 3, -1.f, 2.f)
           || test_requantize_cuda_fixed_input("activation-sigmoid", a, 0.25f, 10.f, 0.f, 4, 0.f, 0.f)
           || test_requantize_cuda_fixed_input("activation-mish", a, 0.25f, 10.f, 0.f, 5, 0.f, 0.f)
           || test_requantize_cuda_fixed_input("activation-hardswish", a, 0.25f, 10.f, 0.f, 6, 0.2f, 0.5f);
}

static int test_requantize_cuda_data_sizes()
{
    const ncnn::Mat a1 = make_int32_input(101);
    const ncnn::Mat a2 = make_int32_input(37, 6);
    const ncnn::Mat a3 = make_int32_input(17, 9, 7);
    const ncnn::Mat a4 = make_int32_input(7, 5, 3, 6);

    return 0
           || test_requantize_cuda_case("dims1-scalar", a1, 1, 1, 0, 0, 0.f, 0.f)
           || test_requantize_cuda_case("dims1-bias", a1, 1, 1, 1, 2, 0.25f, 0.f)
           || test_requantize_cuda_case("dims2-per-row", a2, 6, 6, 6, 0, 0.f, 0.f)
           || test_requantize_cuda_case("dims2-mixed-sizes", a2, 1, 6, 1, 2, 0.5f, 0.f)
           || test_requantize_cuda_case("dims3-per-channel", a3, 7, 7, 7, 0, 0.f, 0.f)
           || test_requantize_cuda_case("dims3-scale-in-scalar", a3, 1, 7, 7, 2, 0.25f, 0.f)
           || test_requantize_cuda_case("dims3-scale-out-scalar", a3, 7, 1, 1, 3, -3.f, 4.f)
           || test_requantize_cuda_case("dims3-no-bias", a3, 7, 7, 0, 1, 0.f, 0.f)
           || test_requantize_cuda_case("dims4-per-channel", a4, 6, 6, 6, 6, 0.2f, 0.5f)
           || test_requantize_cuda_case("dims4-mixed-sizes", a4, 1, 6, 1, 2, 0.5f, 0.f);
}

static int test_requantize_cuda_minimal_shapes()
{
    return 0
           || test_requantize_cuda_case("minimal-dims1", make_int32_input(1), 1, 1, 0, 0, 0.f, 0.f)
           || test_requantize_cuda_case("minimal-dims2", make_int32_input(1, 1), 1, 1, 1, 1, 0.f, 0.f)
           || test_requantize_cuda_case("minimal-dims3", make_int32_input(1, 1, 1), 1, 1, 1, 3, -2.f, 2.f)
           || test_requantize_cuda_case("minimal-dims4", make_int32_input(1, 1, 1, 1), 1, 1, 1, 6, 0.25f, 0.5f);
}

#endif // NCNN_CUDA

int main()
{
    SRAND(7767517);

#if NCNN_CUDA
    return 0
           || test_requantize_cuda_rounding_saturation()
           || test_requantize_cuda_activations()
           || test_requantize_cuda_data_sizes()
           || test_requantize_cuda_minimal_shapes();
#else
    return 0;
#endif
}
