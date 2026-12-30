// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include <cmath>

namespace perf_cuda_gru {

using namespace cuda_test;

extern const char layer[] = "GRU";

static ncnn::Mat matrix(int columns, int rows, bool quantized)
{
    ncnn::Mat values = RandomMat(columns * rows);
    const float factor = quantized ? 63.5f : 0.375f / std::sqrt((float)columns);
    for (int i = 0; i < values.w; i++)
        values[i] *= factor;
    return quantized ? encode(values, Precision::int8) : values;
}

static ncnn::Mat scales(int columns, int rows, int phase)
{
    ncnn::Mat values(rows);
    for (int i = 0; i < rows; i++)
        values[i] = (160 + (i * 13 + phase) % 71) * std::sqrt((float)columns);
    return values;
}

static std::vector<ncnn::Mat> model(ncnn::ParamDict& pd, int width, int outputs, int direction, bool quantized)
{
    const int directions = direction == 2 ? 2 : 1;
    const int rows = 3 * outputs * directions;
    pd.set(0, outputs);
    pd.set(1, width * rows);
    pd.set(2, direction);
    pd.set(8, quantized ? 1 : 0);

    std::vector<ncnn::Mat> weights;
    weights.push_back(matrix(width, rows, quantized));
    weights.push_back(make_input(ncnn::Mat(4 * outputs * directions), 0.125f, 0.f, 11));
    weights.push_back(matrix(outputs, rows, quantized));
    if (quantized)
    {
        weights.push_back(scales(width, rows, 3));
        weights.push_back(scales(outputs, rows, 47));
    }
    return weights;
}

// Bit 0 supplies initial state. Bit 1 requests final state.
static void perf_gru(int width, int steps, int outputs, int direction, int states)
{
    ncnn::ParamDict pd;
    const bool quantized = current_precision() == Precision::int8;
    const auto weights = model(pd, width, outputs, direction, quantized);
    std::vector<ncnn::Mat> inputs = {RandomMat(width, steps)};
    if (states & 1)
    {
        const int directions = direction == 2 ? 2 : 1;
        inputs.push_back(RandomMat(outputs, directions));
    }
    perf_layer(layer, pd, weights, inputs, (states & 2) ? 2 : 1, "out=%d dir=%d states=%d",
               outputs, direction, states);
}

int run()
{
    perf_gru(1, 1, 1, 0, 0);
    perf_gru(17, 7, 13, 1, 1);
    perf_gru(31, 15, 33, 2, 2);
    perf_gru(64, 1, 64, 0, 3);
    perf_gru(80, 32, 128, 0, 0);
    perf_gru(128, 16, 128, 2, 3);
    perf_gru(256, 8, 256, 1, 3);
    perf_gru(512, 4, 512, 0, 0);
    return 0;
}

} // namespace perf_cuda_gru
#endif // NCNN_CUDA
