// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
#include <cmath>

namespace perf_cuda_rotaryembed {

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

    perf_layer("RotaryEmbed", pd, weights, inputs, 1, "w=%d h=%d c=%d interleaved=%d",
               a.w, a.h, a.c, interleaved);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        const ncnn::Mat a3 = layer_perf::make_input(ncnn::Mat(128, 16, 8));
        perf_rotaryembed(a3, layer_perf::make_input(ncnn::Mat(64, 16)), 0);
        perf_rotaryembed(a3, layer_perf::make_input(ncnn::Mat(128, 16)), 1);
        perf_rotaryembed(layer_perf::make_input(ncnn::Mat(256, 32)), layer_perf::make_input(ncnn::Mat(128, 32), 1.f, 0.f, 31), 0);
        perf_rotaryembed(layer_perf::make_input(ncnn::Mat(100000)), layer_perf::make_input(ncnn::Mat(50000, 1), 1.f, 0.f, 31), 1);
    });
}

} // namespace perf_cuda_rotaryembed

int main()
{
    return perf_cuda_rotaryembed::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
