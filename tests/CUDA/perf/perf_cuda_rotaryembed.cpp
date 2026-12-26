// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include <cmath>

namespace perf_cuda_rotaryembed {

using namespace cuda_test;

extern const char layer[] = "RotaryEmbed";

static void perf_rotaryembed(const ncnn::Mat& a, const ncnn::Mat& cache, int interleaved)
{
    ncnn::ParamDict pd;
    pd.set(0, interleaved);

    std::vector<ncnn::Mat> weights;
    std::vector<ncnn::Mat> inputs(3);
    inputs[0] = a;
    inputs[1] = cache.clone();
    inputs[2] = cache.clone();
    for (int y = 0; y < cache.h; ++y)
    {
        const float* angles = cache.row(y);
        float* cosine = inputs[1].row(y);
        float* sine = inputs[2].row(y);
        for (int x = 0; x < cache.w; ++x)
        {
            cosine[x] = std::cos(angles[x]);
            sine[x] = std::sin(angles[x]);
        }
    }

    perf_layer(layer, pd, weights, inputs, 1, "w=%d h=%d c=%d interleaved=%d",
               a.w, a.h, a.c, interleaved);
}

int run()
{
    const ncnn::Mat a3 = make_input(ncnn::Mat(128, 16, 8));
    perf_rotaryembed(a3, make_input(ncnn::Mat(64, 16)), 0);
    perf_rotaryembed(a3, make_input(ncnn::Mat(128, 16)), 1);
    perf_rotaryembed(make_input(ncnn::Mat(256, 32)), make_input(ncnn::Mat(128, 32), 1.f, 0.f, 31), 0);
    perf_rotaryembed(make_input(ncnn::Mat(100000)), make_input(ncnn::Mat(50000, 1), 1.f, 0.f, 31), 1);
    return 0;
}

} // namespace perf_cuda_rotaryembed
#endif // NCNN_CUDA
