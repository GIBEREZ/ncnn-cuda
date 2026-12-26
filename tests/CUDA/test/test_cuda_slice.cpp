// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_slice {

using namespace cuda_test;

extern const char layer[] = "Slice";

static int test_cuda_slice(const ncnn::Mat& a, int axis, const ncnn::Mat& sizes)
{
    ncnn::ParamDict pd;
    pd.set(0, sizes);
    pd.set(1, axis);
    return test_layer(layer, pd, {}, std::vector<ncnn::Mat>{a}, sizes.w, "axis=%d outputs=%d", axis, sizes.w);
}

static int test_cuda_slice_axis()
{
    return 0
           || test_cuda_slice(RandomMat(9, 5, 7), 0, IntArray(2, 1, 4))
           || test_cuda_slice(RandomMat(9, 5, 7), 1, IntArray(3, 2))
           || test_cuda_slice(RandomMat(9, 5, 7), 2, IntArray(4, 5));
}

int run()
{
    return test_cuda_slice_axis();
}

} // namespace test_cuda_slice
#endif // NCNN_CUDA
