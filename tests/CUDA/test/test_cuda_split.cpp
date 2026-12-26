// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_split {

using namespace cuda_test;

extern const char layer[] = "Split";

static int test_cuda_split(const ncnn::Mat& a, int outputs)
{
    return test_layer(layer, {}, {}, std::vector<ncnn::Mat>{a}, outputs, "outputs=%d", outputs);
}

static int test_cuda_split_outputs()
{
    return 0
           || test_cuda_split(RandomMat(1), 2)
           || test_cuda_split(RandomMat(7, 3, 5), 3)
           || test_cuda_split(RandomMat(5, 3, 2, 4), 4);
}

int run()
{
    return test_cuda_split_outputs();
}

} // namespace test_cuda_split
#endif // NCNN_CUDA
