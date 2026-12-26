// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_innerproduct {

using namespace cuda_test;

extern const char layer[] = "InnerProduct";

static int test_cuda_innerproduct(int width, int outputs)
{
    const int size = width * outputs;
    ncnn::ParamDict pd;
    pd.set(0, outputs);
    pd.set(1, 1);
    pd.set(2, size);
    pd.set(8, current_precision() == Precision::int8 ? 1 : 0);

    const auto weights = make_linear_weights(size, outputs, outputs);
    return test_layer(layer, pd, weights, RandomMat(width), "outputs=%d", outputs);
}

static int test_cuda_innerproduct_width()
{
    return 0
           || test_cuda_innerproduct(1, 1)
           || test_cuda_innerproduct(13, 7)
           || test_cuda_innerproduct(128, 32)
           || test_cuda_innerproduct(257, 17);
}

int run()
{
    return test_cuda_innerproduct_width();
}

} // namespace test_cuda_innerproduct
#endif // NCNN_CUDA
