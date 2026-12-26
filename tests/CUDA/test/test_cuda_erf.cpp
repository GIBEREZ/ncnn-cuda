// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_erf {

using namespace cuda_test;

extern const char layer[] = "Erf";

static int test_cuda_erf(const ncnn::Mat& a)
{
    return test_layer(layer, {}, {}, a);
}

static int test_cuda_erf_shapes()
{
    return 0
           || test_cuda_erf(RandomMat(1))
           || test_cuda_erf(RandomMat(129))
           || test_cuda_erf(RandomMat(15, 24))
           || test_cuda_erf(RandomMat(7, 5, 3))
           || test_cuda_erf(RandomMat(3, 4, 5, 7));
}

int run()
{
    return test_cuda_erf_shapes();
}

} // namespace test_cuda_erf
#endif // NCNN_CUDA
