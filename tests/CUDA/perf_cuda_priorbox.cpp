// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_priorbox {

static void perf_priorbox(int w, int h, int image_w, int image_h, int step_mmdetection, int center_mmdetection)
{
    ncnn::Mat min_sizes(1);
    min_sizes[0] = 105.f;
    ncnn::Mat max_sizes(1);
    max_sizes[0] = 150.f;
    ncnn::Mat aspect_ratios(2);
    aspect_ratios[0] = 2.f;
    aspect_ratios[1] = 3.f;

    ncnn::ParamDict pd;
    pd.set(0, min_sizes);
    pd.set(1, max_sizes);
    pd.set(2, aspect_ratios);
    pd.set(7, 1);
    pd.set(9, -233);
    pd.set(10, -233);
    pd.set(13, 0.5f);
    pd.set(14, step_mmdetection);
    pd.set(15, center_mmdetection);

    std::vector<ncnn::Mat> weights;
    std::vector<ncnn::Mat> inputs(2);
    inputs[0] = layer_perf::make_input(ncnn::Mat(w, h, 1));
    inputs[1] = layer_perf::make_input(ncnn::Mat(image_w, image_h, 1), 1.f, 0.f, 31);

    perf_layer("PriorBox", pd, weights, inputs, 1, "feature=%dx%d image=%dx%d step_mmdetection=%d center_mmdetection=%d",
               w, h, image_w, image_h, step_mmdetection, center_mmdetection);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_priorbox(19, 19, 300, 300, 0, 0);
        perf_priorbox(19, 19, 300, 300, 1, 0);
        perf_priorbox(10, 7, 128, 96, 1, 1);
    });
}

} // namespace perf_cuda_priorbox

int main()
{
    return perf_cuda_priorbox::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
