// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

#include <stdio.h>

static void perf_tile_axis(const ncnn::Mat& input, int axis, int tiles, const char* label)
{
    ncnn::ParamDict pd;
    pd.set(0, axis);
    pd.set(1, tiles);

    perf_layer("Tile", pd, std::vector<ncnn::Mat>(), input,
               "axis=%d tiles=%d %s", axis, tiles, label);
}

static void perf_tile_repeats(const ncnn::Mat& input, const std::vector<int>& repeats_array, const char* label)
{
    ncnn::Mat repeats(repeats_array.size());
    int* repeats_ptr = repeats;
    for (size_t i = 0; i < repeats_array.size(); i++)
        repeats_ptr[i] = repeats_array[i];

    ncnn::ParamDict pd;
    pd.set(2, repeats);

    char repeats_text[64];
    int pos = 0;
    for (size_t i = 0; i < repeats_array.size() && pos < (int)sizeof(repeats_text); i++)
        pos += snprintf(repeats_text + pos, sizeof(repeats_text) - pos, "%s%d", i ? "x" : "", repeats_array[i]);

    perf_layer("Tile", pd, std::vector<ncnn::Mat>(), input,
               "repeats=%s %s", repeats_text, label);
}

int main()
{
    perf_tile_axis(PerfMat(4096), 0, 3, "1d width");
    perf_tile_axis(PerfMat(256, 128), 0, 3, "2d height");
    perf_tile_axis(PerfMat(80, 80, 64), 0, 2, "3d channels");
    perf_tile_axis(PerfMat(80, 80, 64), 2, 3, "3d width");
    perf_tile_repeats(PerfMat(80, 80, 64), std::vector<int>{2, 3}, "3d height-width");
    perf_tile_axis(PerfMat(32, 32, 8, 16), 1, 2, "4d depth");
    perf_tile_repeats(PerfMat(32, 24, 6, 8), std::vector<int>{2, 2, 3, 2}, "4d all axes");
    perf_tile_repeats(PerfMat(19), std::vector<int>{2, 3}, "1d to 2d");
    perf_tile_repeats(PerfMat(256, 128), std::vector<int>{2, 2, 3}, "2d to 3d");

    return 0;
}
