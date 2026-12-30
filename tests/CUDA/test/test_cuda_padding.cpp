// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_padding {

using namespace cuda_test;

extern const char layer[] = "Padding";

static int test_cuda_padding(const ncnn::Mat& a, int type)
{
    ncnn::ParamDict pd;
    pd.set(0, 1);
    pd.set(1, 2);
    pd.set(2, 1);
    pd.set(3, 1);
    pd.set(4, type);
    pd.set(5, 0.f);
    return test_layer(layer, pd, {}, a, "type=%d", type);
}

static int test_cuda_padding_channels(const ncnn::Mat& a, int type)
{
    ncnn::ParamDict pd;
    pd.set(0, 1);
    pd.set(2, 2);
    pd.set(4, type);
    pd.set(7, 1);
    pd.set(8, 1);
    std::vector<ncnn::Mat> weights;
    if (type == 0)
    {
        const int channels = a.dims == 3 ? a.c + 2 : a.c;
        pd.set(6, channels);
        ncnn::Mat values(channels);
        for (int q = 0; q < channels; q++)
            values[q] = (float)(q - 2);
        weights.push_back(values);
    }
    return test_layer(layer, pd, weights, a, "type=%d front=1 behind=1 per_channel=%d", type, type == 0);
}

static int test_cuda_padding_type()
{
    return 0
           || test_cuda_padding(RandomMat(7, 5, 3), 0)
           || test_cuda_padding(RandomMat(7, 5, 3), 1)
           || test_cuda_padding(RandomMat(7, 5, 3), 2)
           || test_layer(layer, {}, {}, RandomMat(7, 5, 3), "identity")
           || test_cuda_padding(RandomMat(5), 1)
           || test_cuda_padding(RandomMat(1, 1, 1), 0)
           || test_cuda_padding(RandomMat(28, 28, 8), 2)
           || test_cuda_padding(RandomMat(29, 9, 3), 0)
           || test_cuda_padding(RandomMat(30, 9, 3), 1)
           || test_cuda_padding(RandomMat(31, 9, 3), 2)
           || test_cuda_padding(RandomMat(127, 13), 0)
           || test_cuda_padding(RandomMat(224, 27, 8), 1)
           || test_cuda_padding_channels(RandomMat(35, 9, 5), 0)
           || test_cuda_padding_channels(RandomMat(35, 9, 5), 1)
           || test_cuda_padding_channels(RandomMat(35, 9, 5), 2)
           || test_cuda_padding_channels(RandomMat(35, 9, 3, 5), 0);
}

int run()
{
    return test_cuda_padding_type();
}

} // namespace test_cuda_padding
#endif // NCNN_CUDA
