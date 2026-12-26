// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_multiheadattention {

using namespace cuda_test;

extern const char layer[] = "MultiHeadAttention";

static void perf_multiheadattention(int width, int heads, int queries, int keys, int mask)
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
    perf_layer(layer, pd, weights, inputs, 1, "heads=%d mask=%d", heads, mask);
}

int run()
{
    perf_multiheadattention(128, 4, 128, 128, 0);
    perf_multiheadattention(256, 8, 64, 128, 1);

    return 0;
}

} // namespace perf_cuda_multiheadattention
#endif // NCNN_CUDA
