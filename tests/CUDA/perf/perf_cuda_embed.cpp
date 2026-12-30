// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_embed {

using namespace cuda_test;

extern const char layer[] = "Embed";

static void perf_embed(int words, int width, int vocabulary, int bias, bool q8_0 = false)
{
    const bool int8 = current_precision() == Precision::int8;
    ncnn::ParamDict pd;
    pd.set(0, width);
    pd.set(1, vocabulary);
    pd.set(2, bias);
    pd.set(3, width * vocabulary);
    pd.set(18, q8_0 ? 900 : int8 ? 1 : 0);

    ncnn::Mat indices(words);
    int* ids = indices;
    for (int i = 0; i < words; ++i)
        ids[i] = (i * 7) % (vocabulary + 2) - 1;

    const auto table = make_input(ncnn::Mat(width * vocabulary), int8 ? 64.f : 1.f);
    std::vector<ncnn::Mat> weights = {int8 ? encode(table, Precision::int8) : table};
    if (bias) weights.push_back(RandomMat(width));
    if (q8_0)
    {
        const int blocks = width * vocabulary / 32;
        ncnn::Mat scales(blocks * 2, (size_t)1u);
        unsigned char* bytes = scales;
        for (int i = 0; i < blocks; ++i)
        {
            const unsigned short bits = ncnn::float32_to_float16((i % 17 - 8) / 256.f);
            bytes[i * 2] = (unsigned char)bits;
            bytes[i * 2 + 1] = (unsigned char)(bits >> 8);
        }
        weights.push_back(scales);
    }
    else if (int8)
    {
        ncnn::Mat scale(1);
        scale[0] = 64.f;
        weights.push_back(scale);
    }
    perf_layer(layer, pd, weights, indices, "width=%d vocabulary=%d bias=%d%s", width, vocabulary, bias,
               q8_0 ? " Q8_0 FP16 block multipliers" : "");
}

int run()
{
    perf_embed(257, 128, 1024, 0);
    perf_embed(512, 256, 4096, 1);
    perf_embed(257, 129, 1024, 1);
#if NCNN_WEIGHT_QUANT
    if (current_precision() == Precision::int8)
    {
        perf_embed(257, 128, 1024, 0, true);
        perf_embed(512, 256, 4096, 1, true);
    }
#endif

    return 0;
}

} // namespace perf_cuda_embed
#endif // NCNN_CUDA
