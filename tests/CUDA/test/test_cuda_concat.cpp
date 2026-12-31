// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_concat {

using namespace cuda_test;

extern const char layer[] = "Concat";

static int test_cuda_concat(const ncnn::Mat& a, const ncnn::Mat& b, int axis)
{
    ncnn::ParamDict pd;
    pd.set(0, axis);
    return test_layer(layer, pd, {}, {a, b}, 1, "axis=%d", axis);
}

static int test_cuda_concat_many()
{
    std::vector<ncnn::Mat> inputs;
    for (int i = 0; i < 9; ++i)
        inputs.push_back(make_input(ncnn::Mat(1 + i, 5, 3), 127.f, 0.f, i));
    ncnn::ParamDict pd;
    pd.set(0, -1);
    return test_layer(layer, pd, {}, inputs, 1, "axis=-1 inputs=9");
}

static int test_cuda_concat_three(const ncnn::Mat& a, const ncnn::Mat& b, const ncnn::Mat& c, int axis)
{
    ncnn::ParamDict pd;
    pd.set(0, axis);
    return test_layer(layer, pd, {}, {a, b, c}, 1, "axis=%d inputs=3", axis);
}

static int test_cuda_concat_axis()
{
    return 0
           || test_cuda_concat(RandomMat(11), RandomMat(7), 0)
           || test_cuda_concat(RandomMat(5, 7, 3), RandomMat(5, 7, 4), 0)
           || test_cuda_concat(RandomMat(5, 7, 3), RandomMat(5, 9, 3), 1)
           || test_cuda_concat(RandomMat(5, 7, 3), RandomMat(9, 7, 3), 2)
           || test_cuda_concat(RandomMat(1), RandomMat(1), -1)
           || test_cuda_concat(RandomMat(7, 3), RandomMat(7, 5), -2)
           || test_cuda_concat(RandomMat(16, 3), RandomMat(32, 3), -1)
           || test_cuda_concat(RandomMat(8, 5, 3), RandomMat(24, 5, 3), -1)
           || test_cuda_concat(RandomMat(28, 4, 3), RandomMat(20, 4, 3), -1)
           || test_cuda_concat(RandomMat(5, 3, 2, 3), RandomMat(5, 3, 2, 2), -4)
           || test_cuda_concat(RandomMat(5, 3, 2, 3), RandomMat(5, 3, 1, 3), -3)
           || test_cuda_concat(RandomMat(5, 3, 2, 3), RandomMat(5, 4, 2, 3), -2)
           || test_cuda_concat(RandomMat(5, 3, 2, 3), RandomMat(3, 3, 2, 3), -1)
           || test_cuda_concat(RandomMat(160, 1), RandomMat(160, 17), 0)
           || test_cuda_concat_three(RandomMat(7, 5, 1), RandomMat(7, 5, 3), RandomMat(7, 5, 2), -3)
           || test_cuda_concat_three(RandomMat(64, 4, 5), RandomMat(64, 4, 5), RandomMat(64, 4, 5), 0)
           || test_cuda_concat_three(RandomMat(6400, 4), RandomMat(1600, 4), RandomMat(400, 4), 1)
           || test_cuda_concat_three(RandomMat(1, 9), RandomMat(129, 9), RandomMat(3, 9), -1)
           || test_cuda_concat_many();
}

int run()
{
    return test_cuda_concat_axis();
}

} // namespace test_cuda_concat
#endif // NCNN_CUDA
