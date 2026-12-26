// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_multiheadattention {

using namespace cuda_test;

extern const char layer[] = "MultiHeadAttention";

static int test_cuda_multiheadattention(int width, int heads, int queries, int keys, int mask)
{
    ncnn::ParamDict pd;
    pd.set(0, width);
    pd.set(1, heads);
    pd.set(2, width * width);
    pd.set(3, width);
    pd.set(4, width);
    pd.set(5, mask);

    std::vector<ncnn::Mat> weights;
    for (unsigned i = 0; i < 4; ++i)
    {
        weights.push_back(make_input(ncnn::Mat(width * width), 0.03125f, 0.f, i * 19));
        weights.push_back(make_input(ncnn::Mat(width), 0.0625f, 0.f, i * 13));
    }
    std::vector<ncnn::Mat> inputs = {RandomMat(width, queries), RandomMat(width, keys), RandomMat(width, keys)};
    if (mask) inputs.push_back(RandomMat(keys, queries));
    return test_layer(layer, pd, weights, inputs, 1, "heads=%d mask=%d", heads, mask);
}

static int test_cuda_multiheadattention_attention_mask()
{
    return 0
           || test_cuda_multiheadattention(16, 2, 7, 7, 0)
           || test_cuda_multiheadattention(32, 4, 5, 9, 1)
           || test_cuda_multiheadattention(64, 4, 1, 17, 1);
}

int run()
{
    return test_cuda_multiheadattention_attention_mask();
}

} // namespace test_cuda_multiheadattention
#endif // NCNN_CUDA
