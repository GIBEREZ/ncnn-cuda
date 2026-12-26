// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"
#include "support/gemm_fixture.h"

#if NCNN_CUDA
namespace test_cuda_gemm {

using namespace cuda_test;

extern const char layer[] = "Gemm";

static int test_cuda_gemm(int m, int n, int k, bool constant_b)
{
    ncnn::ParamDict pd;
    pd.set(3, 1);
    pd.set(5, int(constant_b));
    pd.set(6, 1);
    pd.set(8, n);
    pd.set(9, k);
    pd.set(10, -1);

    const auto a = make_input(ncnn::Mat(k, m), 0.25f);
    const auto b = make_input(ncnn::Mat(k, n), 0.125f, 0.f, 31);
    if (constant_b) return test_layer(layer, pd, {b}, a, "constantB=1 n=%d", n);
    return test_layer(layer, pd, {}, {a, b}, 1, "constantB=0");
}

static int test_cuda_gemm_dynamic_b()
{
    return 0
           || test_cuda_gemm(1, 5, 7, false)
           || test_cuda_gemm(13, 17, 31, false)
           || test_cuda_gemm(16, 32, 64, false);
}

static int test_cuda_gemm_constant_b()
{
    return 0
           || test_cuda_gemm(1, 17, 13, true)
           || test_cuda_gemm(7, 5, 13, true)
           || test_cuda_gemm(32, 32, 128, true);
}

static int test_cuda_gemm_w8a8(int m, int n, int k, bool bias)
{
    ncnn::ParamDict pd;
    pd.set(3, 1);
    pd.set(5, 1);
    pd.set(6, 1);
    pd.set(8, n);
    pd.set(9, k);
    pd.set(10, bias ? 4 : -1);
    pd.set(18, 2);

    const auto b = make_input(ncnn::Mat(k, n), 63.f);
    std::vector<ncnn::Mat> weights = {encode(b, Precision::int8)};
    if (bias) weights.push_back(make_input(ncnn::Mat(n, 1), 0.125f));
    ncnn::Mat scale(1);
    scale[0] = 64.f;
    weights.push_back(scale);

    const auto a = make_input(ncnn::Mat(k, m), 0.875f, 0.013f, 11);
    return test_layer(layer, pd, weights, a, "W8A8 n=%d bias=%d", n, bias);
}

int run()
{
    if (current_precision() == Precision::int8)
    {
        return 0
               || test_cuda_gemm_w8a8(1, 13, 31, false)
               || test_cuda_gemm_w8a8(5, 37, 67, true)
               || test_cuda_gemm_w8a8(16, 32, 128, false);
    }

    return 0
           || test_cuda_gemm_dynamic_b()
           || test_cuda_gemm_constant_b()
           || check_special_paths();
}

} // namespace test_cuda_gemm
#endif // NCNN_CUDA
