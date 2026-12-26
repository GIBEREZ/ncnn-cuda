// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_mish {

using namespace cuda_test;

extern const char layer[] = "Mish";

static int test_cuda_mish(const ncnn::Mat& a)
{
    return test_layer(layer, {}, {}, a);
}

static int test_cuda_mish_shapes()
{
    return 0
           || test_cuda_mish(RandomMat(1))
           || test_cuda_mish(RandomMat(129))
           || test_cuda_mish(RandomMat(15, 24))
           || test_cuda_mish(RandomMat(7, 5, 3))
           || test_cuda_mish(RandomMat(3, 4, 5, 7));
}

int run()
{
    return test_cuda_mish_shapes();
}

} // namespace test_cuda_mish
#endif // NCNN_CUDA
