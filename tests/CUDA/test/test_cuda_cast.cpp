// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_cast {

using namespace cuda_test;

extern const char layer[] = "Cast";

static int test_cuda_cast(const ncnn::Mat& a)
{
    const auto p = current_precision();
    const int from = p == Precision::fp32 ? 1 : p == Precision::fp16 ? 2 : p == Precision::bf16 ? 4 : 3;
    const int to = from == 1 ? 2 : 1;
    ncnn::ParamDict pd;
    pd.set(0, from);
    pd.set(1, to);
    return test_layer(layer, pd, {}, a, "type_from=%d type_to=%d", from, to);
}

static int test_cuda_cast_storage()
{
    return 0
           || test_cuda_cast(make_input(ncnn::Mat(17), 32.f))
           || test_cuda_cast(make_input(ncnn::Mat(7, 3, 5), 64.f));
}

int run()
{
    return test_cuda_cast_storage();
}

} // namespace test_cuda_cast
#endif // NCNN_CUDA
