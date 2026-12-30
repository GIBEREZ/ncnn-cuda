// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_deconvolutiondepthwise {

using namespace cuda_test;

extern const char layer[] = "DeconvolutionDepthWise";

static int test_cuda_deconvolutiondepthwise(const ncnn::Mat& a, int outputs, int kernel, int stride, int groups, int output_pad)
{
    const int channels = a.c;
    const int size = outputs * channels / groups * kernel * kernel;
    ncnn::ParamDict pd;
    pd.set(0, outputs);
    pd.set(1, kernel);
    pd.set(2, 1);
    pd.set(3, stride);
    pd.set(4, kernel / 2);
    pd.set(5, 1);
    pd.set(6, size);
    pd.set(7, groups);
    pd.set(18, output_pad);

    const auto weights = make_linear_weights(size, outputs, groups);
    return test_layer(layer, pd, weights, a, "out=%d kernel=%d stride=%d groups=%d output_pad=%d",
                      outputs, kernel, stride, groups, output_pad);
}

static int test_cuda_deconvolutiondepthwise_dynamic(int groups, bool bias)
{
    ncnn::ParamDict pd;
    pd.set(28, 1);
    pd.set(3, 2);
    pd.set(13, 1);
    pd.set(4, 1);
    pd.set(14, 0);
    pd.set(15, 2);
    pd.set(5, (int)bias);
    pd.set(7, groups);
    pd.set(9, 1);
    pd.set(18, 1);
    pd.set(19, 0);

    const int outputs_per_group = 6 / groups;
    const int kernel = groups == 6 ? 12 : 5;
    std::vector<ncnn::Mat> inputs = {RandomMat(17, 3, 6), RandomMat(kernel, 1, outputs_per_group, 6)};
    if (bias)
        inputs.push_back(RandomMat(3, 1, 2));
    return test_layer(layer, pd, {}, inputs, 1, "dynamic=1 group=%d bias=%d", groups, (int)bias);
}

static int test_cuda_deconvolutiondepthwise_groups()
{
    return 0
           || test_cuda_deconvolutiondepthwise(RandomMat(7, 5, 4), 4, 3, 1, 4, 0)
           || test_cuda_deconvolutiondepthwise(RandomMat(7, 5, 4), 4, 3, 2, 2, 1)
           || test_cuda_deconvolutiondepthwise(RandomMat(7, 5, 4), 8, 1, 1, 2, 0);
}

int run()
{
    int ret = test_cuda_deconvolutiondepthwise_groups();
    ret |= test_cuda_deconvolutiondepthwise(RandomMat(1, 1, 1), 1, 1, 1, 1, 0);
    ret |= test_cuda_deconvolutiondepthwise(RandomMat(33, 5, 5), 5, 3, 2, 5, 1);
    ret |= test_cuda_deconvolutiondepthwise(RandomMat(15, 7, 8), 8, 4, 2, 8, 0);
    ret |= test_cuda_deconvolutiondepthwise(RandomMat(15, 5, 8), 16, 3, 1, 2, 0);
    ret |= test_cuda_deconvolutiondepthwise(RandomMat(16, 4, 8), 16, 3, 1, 2, 0);
    ret |= test_cuda_deconvolutiondepthwise(RandomMat(17, 5, 16), 32, 3, 1, 2, 0);
    ret |= test_cuda_deconvolutiondepthwise(RandomMat(17, 3, 6), 9, 3, 1, 3, 0);
    ret |= test_cuda_deconvolutiondepthwise_dynamic(6, false);
    ret |= test_cuda_deconvolutiondepthwise_dynamic(2, true);
    return ret;
}

} // namespace test_cuda_deconvolutiondepthwise
#endif // NCNN_CUDA
