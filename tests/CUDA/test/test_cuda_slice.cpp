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

static int test_cuda_slice_indices()
{
    ncnn::ParamDict pd;
    pd.set(1, -1);
    pd.set(2, IntArray(1, 4, -5, -2));
    const ncnn::Mat input = make_input(ncnn::Mat(17, 3, 2, 5), 127.f);
    return test_layer(layer, pd, {}, std::vector<ncnn::Mat>{input}, 5, "axis=-1 indices=1,4,-5,-2");
}

static int test_cuda_slice_axis()
{
    return 0
           || test_cuda_slice(RandomMat(9, 5, 7), 0, IntArray(2, 1, 4))
           || test_cuda_slice(RandomMat(9, 5, 7), 1, IntArray(3, 2))
           || test_cuda_slice(RandomMat(9, 5, 7), 2, IntArray(4, 5))
           || test_cuda_slice(RandomMat(3), -1, IntArray(1, 2))
           || test_cuda_slice(RandomMat(7, 5), -2, IntArray(-233, -233))
           || test_cuda_slice(RandomMat(48, 5), -1, IntArray(16, 32))
           || test_cuda_slice(RandomMat(48, 4, 3), -1, IntArray(28, 20))
           || test_cuda_slice(RandomMat(24, 2, 3), -1, IntArray(8, 16))
           || test_cuda_slice(RandomMat(5, 3, 3, 5), -4, IntArray(1, 4))
           || test_cuda_slice(RandomMat(5, 3, 3, 5), -3, IntArray(2, 1))
           || test_cuda_slice(RandomMat(5, 3, 3, 5), -2, IntArray(-233, -233))
           || test_cuda_slice_indices();
}

int run()
{
    return test_cuda_slice_axis();
}

} // namespace test_cuda_slice
#endif // NCNN_CUDA
