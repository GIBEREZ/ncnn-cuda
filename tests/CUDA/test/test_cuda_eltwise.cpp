// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_eltwise {

using namespace cuda_test;

extern const char layer[] = "Eltwise";

static int test_cuda_eltwise(int operation, bool weighted)
{
    ncnn::ParamDict pd;
    pd.set(0, operation);
    std::vector<ncnn::Mat> inputs = {RandomMat(9, 3, 5), RandomMat(9, 3, 5)};
    if (weighted)
    {
        inputs.push_back(RandomMat(9, 3, 5));
        ncnn::Mat coeffs(3);
        coeffs[0] = 0.5f;
        coeffs[1] = -1.f;
        coeffs[2] = 2.f;
        pd.set(1, coeffs);
    }
    return test_layer(layer, pd, {}, inputs, 1, "operation=%d weighted=%d", operation, weighted);
}

static int test_cuda_eltwise_operation()
{
    return 0
           || test_cuda_eltwise(0, false)
           || test_cuda_eltwise(1, false)
           || test_cuda_eltwise(1, true)
           || test_cuda_eltwise(2, false);
}

int run()
{
    return test_cuda_eltwise_operation();
}

} // namespace test_cuda_eltwise
#endif // NCNN_CUDA
