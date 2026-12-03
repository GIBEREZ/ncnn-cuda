// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_rotaryembed_1d(int width, int cache_width, int interleaved)
{
    ncnn::ParamDict pd;
    pd.set(0, interleaved);

    std::vector<ncnn::Mat> weights(0);
    std::vector<ncnn::Mat> inputs(3);
    inputs[0] = PerfMat(width);
    inputs[1] = PerfMat(cache_width, 1, 1);
    inputs[2] = PerfMat(cache_width, 1, 1);

    perf_layer("RotaryEmbed", pd, weights, inputs, 1, "general 1d w=%d cache=%d interleaved=%d", width, cache_width, interleaved);
}

static void perf_rotaryembed_2d(int width, int positions, int cache_width, int interleaved)
{
    ncnn::ParamDict pd;
    pd.set(0, interleaved);

    std::vector<ncnn::Mat> weights(0);
    std::vector<ncnn::Mat> inputs(3);
    inputs[0] = PerfMat(width, positions);
    inputs[1] = PerfMat(cache_width, positions, 1);
    inputs[2] = PerfMat(cache_width, positions, 1);

    perf_layer("RotaryEmbed", pd, weights, inputs, 1, "general 2d w=%d h=%d cache=%d interleaved=%d", width, positions, cache_width, interleaved);
}

static void perf_rotaryembed_3d(int width, int positions, int heads, int cache_width, int interleaved)
{
    ncnn::ParamDict pd;
    pd.set(0, interleaved);

    std::vector<ncnn::Mat> weights(0);
    std::vector<ncnn::Mat> inputs(3);
    inputs[0] = PerfMat(width, positions, heads);
    inputs[1] = PerfMat(cache_width, positions, 1);
    inputs[2] = PerfMat(cache_width, positions, 1);

    perf_layer("RotaryEmbed", pd, weights, inputs, 1, "general 3d w=%d h=%d c=%d cache=%d interleaved=%d", width, positions, heads, cache_width, interleaved);
}

static void perf_rotaryembed_4d(int width, int positions, int heads, int cache_width, int interleaved)
{
    ncnn::ParamDict pd;
    pd.set(0, interleaved);

    std::vector<ncnn::Mat> weights(0);
    std::vector<ncnn::Mat> inputs(3);
    inputs[0] = PerfMat(width, positions, 1, heads);
    inputs[1] = PerfMat(cache_width, positions, 1);
    inputs[2] = PerfMat(cache_width, positions, 1);

    perf_layer("RotaryEmbed", pd, weights, inputs, 1, "general 4d w=%d h=%d d=1 c=%d cache=%d interleaved=%d", width, positions, heads, cache_width, interleaved);
}

static void perf_rotaryembed_h3(int tokens)
{
    ncnn::ParamDict pd;
    pd.set(0, 0);

    std::vector<ncnn::Mat> weights(0);
    std::vector<ncnn::Mat> inputs(3);
    inputs[0] = PerfMat(64, tokens, 80);
    inputs[1] = PerfMat(64, tokens, 1);
    inputs[2] = PerfMat(64, tokens, 1);

    perf_layer("RotaryEmbed", pd, weights, inputs, 1, "H3 w=64 h=%d c=80 interleaved=0 fullcache", tokens);
}

int main()
{
    perf_rotaryembed_1d(128, 128, 0);
    perf_rotaryembed_2d(128, 257, 128, 0);
    perf_rotaryembed_2d(128, 257, 64, 0);
    perf_rotaryembed_3d(128, 257, 16, 64, 0);
    perf_rotaryembed_3d(128, 129, 16, 64, 1);
    perf_rotaryembed_4d(128, 257, 16, 64, 0);

    perf_rotaryembed_h3(127);
    perf_rotaryembed_h3(128);
    perf_rotaryembed_h3(257);
    perf_rotaryembed_h3(1024);

    return 0;
}
