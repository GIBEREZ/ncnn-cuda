// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include <cmath>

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

static void perf_quantized(int term, int width, int heads, int rows, int keys, int past, bool cross)
{
    ncnn::ParamDict pd;
    pd.set(0, width);
    pd.set(1, heads);
    pd.set(2, width * width);
    pd.set(5, 1);
    pd.set(7, past >= 0 ? 1 : 0);
    pd.set(18, term);

    const int bits = term >= 400 ? term / 100 : 8;
    const int block = term >= 400 ? 32 << (term % 10) : 0;
    const bool smooth = term >= 400 && term % 100 / 10 == 1;
    std::vector<ncnn::Mat> weights(smooth ? 16 : 12);
    for (int i = 0; i < 4; ++i)
    {
        const int stride = (width * bits + 7) / 8;
        ncnn::Mat packed(stride * width, (size_t)1u);
        unsigned char* data = packed;
        for (int j = 0; j < packed.w; ++j)
            data[j] = (unsigned char)(j * 101u + (j / stride) * 43u + i * 31u + j / 11);
        weights[2 * i] = packed;
        weights[2 * i + 1] = make_input(ncnn::Mat(width), 0.0625f, 0.f, i * 7);
        const int count = block ? width * ((width + block - 1) / block) : i == 3 ? 1 : width;
        weights[8 + i] = make_input(ncnn::Mat(count), (float)(1 << bits), (float)(12 << bits), i * 13);
        if (smooth)
            weights[12 + i] = make_input(ncnn::Mat(width), 0.75f, 1.25f, i * 11);
    }
    std::vector<ncnn::Mat> inputs = {RandomMat(width, rows)};
    if (cross)
    {
        inputs.push_back(RandomMat(width, keys));
        inputs.push_back(RandomMat(width, keys));
    }
    const int length = cross ? (past > 0 ? past : keys) : rows + (past > 0 ? past : 0);
    inputs.push_back(RandomMat(length, rows));
    if (past >= 0)
    {
        inputs.push_back(past ? RandomMat(width / heads, past, heads) : ncnn::Mat());
        inputs.push_back(past ? RandomMat(width / heads, past, heads) : ncnn::Mat());
    }
    perf_layer(layer, pd, weights, inputs, past >= 0 ? 3 : 1,
               "term=%d heads=%d cross=%d past=%d mask=1", term, heads, cross, past);
}

static void perf_decode()
{
    const int width = 128;
    const int heads = 4;
    ncnn::ParamDict pd;
    pd.set(0, width);
    pd.set(1, heads);
    pd.set(2, width * width);
    pd.set(5, 1);
    pd.set(7, 1);
    std::vector<ncnn::Mat> weights;
    for (unsigned i = 0; i < 4; ++i)
    {
        weights.push_back(make_input(ncnn::Mat(width * width), 0.03125f, 0.f, i * 19));
        weights.push_back(make_input(ncnn::Mat(width), 0.0625f, 0.f, i * 13));
    }
    std::vector<ncnn::Mat> inputs = {RandomMat(width, 1), RandomMat(128, 1),
                                     RandomMat(32, 127, heads), RandomMat(32, 127, heads)};
    perf_layer(layer, pd, weights, inputs, 3, "heads=4 past=127 mask=1");
}

// A local generator keeps the same finite, nonzero inputs and independent
// projection weights across token counts, precisions and benchmark repeats.
static ncnn::Mat prefill_data(ncnn::Mat m, unsigned seed, float amplitude)
{
    float* p = m;
    for (int i = 0; i < m.w * m.h; ++i)
    {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        p[i] = ((int)(seed >> 16) - 32768 + 0.5f) * (amplitude / 32768.f);
    }
    return m;
}

struct Prefill
{
    int width;
    int heads;
    int queries;
    int keys;
    int sources;
    int mask;
};

static void prefill_case(const Prefill& c)
{
    const int embed = c.width * c.heads;
    ncnn::ParamDict pd;
    pd.set(0, embed);
    pd.set(1, c.heads);
    pd.set(2, embed * embed);
    pd.set(5, c.mask);

    std::vector<ncnn::Mat> weights;
    for (unsigned i = 0; i < 4; ++i)
    {
        weights.push_back(prefill_data(ncnn::Mat(embed * embed), 1931u + i * 31, 0.5f / sqrtf((float)embed)));
        weights.push_back(prefill_data(ncnn::Mat(embed), 217u + i * 13, 0.0625f));
    }
    const ncnn::Mat q = prefill_data(ncnn::Mat(embed, c.queries), 349u, 1.5f);
    std::vector<ncnn::Mat> inputs = {q};
    if (c.sources == 3 && c.queries == c.keys)
    {
        inputs.push_back(q);
        inputs.push_back(q);
    }
    else
    {
        if (c.sources >= 2) inputs.push_back(prefill_data(ncnn::Mat(embed, c.keys), 773u, 1.5f));
        if (c.sources == 3) inputs.push_back(prefill_data(ncnn::Mat(embed, c.keys), 997u, 1.5f));
    }
    if (c.mask)
        inputs.push_back(prefill_data(ncnn::Mat(c.keys, c.queries), 223u, 0.5f));
    perf_layer(layer, pd, weights, inputs, 1, "prefill width=%d heads=%d q=%d k=%d sources=%d mask=%d",
                      c.width, c.heads, c.queries, c.keys, c.sources, c.mask);
}

static void prefill_cases()
{
    // The single-input form shares one GPU tensor for all three projections.
    // Also exercise three equal views and non-square, independently sized K/V.
    const Prefill cases[] = {
        {64, 12, 145, 145, 1, 0},
        {64, 12, 145, 145, 3, 0},
        {64, 12, 127, 127, 1, 0},
        {64, 12, 144, 144, 1, 0},
        {64, 12, 192, 192, 1, 0},
        {64, 12, 196, 196, 1, 0},
        {64, 12, 197, 197, 1, 0},
        {64, 12, 257, 257, 1, 0},
        {64, 3, 47, 129, 2, 0},
        {64, 3, 48, 129, 2, 0},
        {64, 6, 97, 47, 3, 0},
        {64, 6, 97, 48, 3, 0},
        {64, 8, 129, 197, 3, 1},
        {64, 4, 145, 73, 3, 0},
        {63, 3, 65, 129, 2, 0},
        {65, 3, 65, 129, 3, 0},
        {80, 4, 145, 193, 3, 0},
        {96, 6, 197, 197, 1, 0},
        {32, 8, 129, 193, 2, 0},
        {64, 8, 32, 32, 1, 0}
    };
    for (const Prefill& c : cases)
    {
        if (current_precision() != Precision::fp32 && !(c.width == 64 && c.queries == 145 && c.sources == 1)
            && !(c.width == 64 && c.mask))
            continue;
        prefill_case(c);
    }
}

int run()
{
    if (current_precision() == Precision::int8)
    {
#if NCNN_INT8
        perf_quantized(2, 128, 4, 128, 128, -1, false);
        perf_quantized(2, 256, 8, 64, 128, -1, true);
        perf_quantized(2, 128, 4, 1, 1, 127, false);
        perf_quantized(2, 75, 3, 3, 11, 31, true);
#endif
#if NCNN_WEIGHT_QUANT
        perf_quantized(400, 128, 4, 64, 64, -1, false);
        perf_quantized(611, 132, 4, 32, 65, -1, true);
        perf_quantized(800, 128, 4, 128, 128, -1, false);
        perf_quantized(811, 256, 8, 64, 128, -1, true);
        perf_quantized(812, 129, 3, 1, 1, 127, false);
#endif
        return 0;
    }

    perf_multiheadattention(128, 4, 128, 128, 0);
    perf_multiheadattention(256, 8, 64, 128, 1);
    perf_multiheadattention(64, 4, 33, 97, 0);
    perf_multiheadattention(128, 4, 96, 256, 1);
    perf_decode();
    prefill_cases();

    return 0;
}

} // namespace perf_cuda_multiheadattention
#endif // NCNN_CUDA
