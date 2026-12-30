// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_eltwise {

using namespace cuda_test;

extern const char layer[] = "Eltwise";

static int test_cuda_eltwise(int operation, bool weighted, int w = 9, int h = 3, int c = 5)
{
    ncnn::ParamDict pd;
    pd.set(0, operation);
    std::vector<ncnn::Mat> inputs = {RandomMat(w, h, c), RandomMat(w, h, c)};
    if (weighted)
    {
        inputs.push_back(RandomMat(w, h, c));
        ncnn::Mat coeffs(3);
        coeffs[0] = 0.5f;
        coeffs[1] = -1.f;
        coeffs[2] = 2.f;
        pd.set(1, coeffs);
    }
    return test_layer(layer, pd, {}, inputs, 1, "operation=%d weighted=%d", operation, weighted);
}

static int test_weighted_sum(int count)
{
    ncnn::ParamDict pd;
    pd.set(0, 1);
    std::vector<ncnn::Mat> inputs;
    ncnn::Mat coeffs(count);
    for (int i = 0; i < count; ++i)
    {
        inputs.push_back(make_input(ncnn::Mat(5, 3, 2, 4), 0.25f, 0.f, 11 * i));
        coeffs[i] = i % 2 == 0 ? 0.5f : -1.f;
    }
    pd.set(1, coeffs);
    return test_layer(layer, pd, {}, inputs, 1, "weighted sum inputs=%d", count);
}

static int test_cuda_eltwise_operation()
{
    return 0
           || test_cuda_eltwise(0, false)
           || test_cuda_eltwise(1, false)
           || test_cuda_eltwise(1, true)
           || test_cuda_eltwise(2, false)
           || test_cuda_eltwise(0, false, 1, 1, 1)
           || test_cuda_eltwise(2, false, 257, 1, 3)
           || test_cuda_eltwise(0, false, 56, 56, 64)
           || test_cuda_eltwise(1, false, 56, 56, 64)
           || test_cuda_eltwise(2, false, 56, 56, 64)
           || test_weighted_sum(2)
           || test_weighted_sum(8)
           || test_weighted_sum(9);
}

int run()
{
    return test_cuda_eltwise_operation();
}

} // namespace test_cuda_eltwise
#endif // NCNN_CUDA
