// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "gemm_fixture.h"

#include <cmath>
#include <limits>
#include <memory>
#include <stdio.h>
#include <vector>

#if NCNN_CUDA
namespace test_cuda_gemm {

static void set_value(ncnn::Mat& m, int index, float value, const ncnn::Option& opt)
{
    if (opt.use_bf16_storage)
        ((unsigned short*)m.data)[index] = ncnn::float32_to_bfloat16(value);
    else if (opt.use_fp16_storage)
        ((unsigned short*)m.data)[index] = ncnn::float32_to_float16(value);
    else
        m[index] = value;
}

static int test_cuda_gemm_shape(GemmFixture& fixture, int M, int N, int K, int sign, bool zero_alpha)
{
    const auto& opt = fixture.opt;
    const bool narrow = opt.use_fp16_storage || opt.use_bf16_storage;
    const size_t elemsize = narrow ? 2u : 4u;
    ncnn::Mat a(K, M, elemsize);
    ncnn::Mat b(K, N, elemsize);
    if (a.empty() || b.empty())
        return -1;

    // TF32 drops the low bit of 1 + 2^-13. In the narrow cases a half
    // accumulator loses the quarter increments after the leading 1024.
    const float av = narrow ? 1.f : 1.f + 1.f / 8192;
    for (int i = 0; i < M; i++)
        for (int k = 0; k < K; k++)
            set_value(a, i * K + k, (i % 2 ? -sign : sign) * av, opt);
    for (int j = 0; j < N; j++)
        for (int k = 0; k < K; k++)
        {
            const float bv = !narrow ? 1.f : k == 0 ? 1024.f : k == K - 1 ? 0.5f : 0.25f;
            set_value(b, j * K + k, j % 2 ? -bv : bv, opt);
        }
    if (zero_alpha)
    {
        // NCNN multiplies by alpha after the dot product. Both rows must
        // stay NaN, including when the device result is stored as BF16.
        set_value(a, 0, std::numeric_limits<float>::infinity(), opt);
        set_value(a, K, std::numeric_limits<float>::quiet_NaN(), opt);
    }

    ncnn::Mat result;
    if (fixture.forward({a, b}, result)) return -1;
    if (result.empty() || result.dims != 2 || result.w != N || result.h != M || result.elemsize != elemsize)
        return -1;

    // Both chosen K values are multiples of 32. The reference is exactly
    // representable in the corresponding output format, so require equality.
    const float dot = narrow ? 1024.f + K * 0.25f : av * K;
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++)
        {
            const int index = i * N + j;
            float actual;
            if (opt.use_bf16_storage)
                actual = ncnn::bfloat16_to_float32(((const unsigned short*)result.data)[index]);
            else if (opt.use_fp16_storage)
                actual = ncnn::float16_to_float32(((const unsigned short*)result.data)[index]);
            else
                actual = result[index];
            const float expected = zero_alpha ? 0.f : ((i + j) % 2 ? -sign : sign) * dot;
            const bool expect_nan = zero_alpha && i < 2;
            if (expect_nan ? !std::isnan(actual) : actual != expected)
            {
                fprintf(stderr, "Gemm M=%d N=%d K=%d row=%d col=%d actual=%g expected=%g\n",
                        M, N, K, i, j, actual, expect_nan ? std::numeric_limits<float>::quiet_NaN() : expected);
                return -1;
            }
        }
    return 0;
}

static int test_cuda_gemm_dispatch(int precision, int sign, bool zero_alpha)
{
    ncnn::Option opt = cuda_test::fp32_options();
    opt.use_cuda = true;
    opt.use_packing_layout = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = precision == 1;
    opt.use_bf16_storage = precision == 2;
    opt.use_fp16_arithmetic = false;

    ncnn::ParamDict pd;
    pd.set(0, zero_alpha ? 0.f : 1.f);
    pd.set(3, 1);
    pd.set(6, 1);
    pd.set(10, -1);
    GemmFixture fixture;
    if (fixture.init(opt) || fixture.op->load_param(pd) || fixture.prepare()) return -1;

    const int ret = test_cuda_gemm_shape(fixture, 256, 32, 1024, sign, zero_alpha)
                    || test_cuda_gemm_shape(fixture, 3, 17, 32, sign, zero_alpha)
                    || test_cuda_gemm_shape(fixture, 256, 32, 1024, -sign, zero_alpha);
    return fixture.finish() || ret;
}

int check_dispatch(cuda_test::Precision storage)
{
    const int precision = static_cast<int>(storage);
    // Recreate the layer between runs to catch stale plans or pointers.
    return 0
           || test_cuda_gemm_dispatch(precision, 1, false)
           || test_cuda_gemm_dispatch(precision, 1, true)
           || test_cuda_gemm_dispatch(precision, -1, false);
}

} // namespace test_cuda_gemm
#endif // NCNN_CUDA
