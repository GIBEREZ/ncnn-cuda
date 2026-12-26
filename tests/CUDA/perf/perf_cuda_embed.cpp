// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_embed {

using namespace cuda_test;

extern const char layer[] = "Embed";

static void perf_embed(int words, int width, int vocabulary, int bias)
{
    const bool int8 = current_precision() == Precision::int8;
    ncnn::ParamDict pd;
    pd.set(0, width);
    pd.set(1, vocabulary);
    pd.set(2, bias);
    pd.set(3, width * vocabulary);
    pd.set(18, int8 ? 1 : 0);

    ncnn::Mat indices(words);
    int* ids = indices;
    for (int i = 0; i < words; ++i)
        ids[i] = (i * 7) % (vocabulary + 2) - 1;

    const auto table = make_input(ncnn::Mat(width * vocabulary), int8 ? 64.f : 1.f);
    std::vector<ncnn::Mat> weights = {int8 ? encode(table, Precision::int8) : table};
    if (bias) weights.push_back(RandomMat(width));
    if (int8)
    {
        ncnn::Mat scale(1);
        scale[0] = 64.f;
        weights.push_back(scale);
    }
    perf_layer(layer, pd, weights, indices, "width=%d vocabulary=%d bias=%d", width, vocabulary, bias);
}

int run()
{
    perf_embed(257, 128, 1024, 0);
    perf_embed(512, 256, 4096, 1);

    return 0;
}

} // namespace perf_cuda_embed
#endif // NCNN_CUDA
