// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_reshape {

static void perf_reshape(const ncnn::Mat& a, int w, int h, int c)
{
    ncnn::ParamDict pd;
    pd.set(0, w);
    pd.set(1, h);
    pd.set(2, c);

    std::vector<ncnn::Mat> weights;

    perf_layer("Reshape", pd, weights, a, "shape=[%d,%d,%d]", w, h, c);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_reshape(layer_perf::make_input(ncnn::Mat(5, 7, 24)), 40, 21, 1);
        perf_reshape(layer_perf::make_input(ncnn::Mat(28, 28, 128)), 3584, 28, 1);
        perf_reshape(layer_perf::make_input(ncnn::Mat(840)), 20, 42, 1);
    });
}

} // namespace perf_cuda_reshape

int main()
{
    return perf_cuda_reshape::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
