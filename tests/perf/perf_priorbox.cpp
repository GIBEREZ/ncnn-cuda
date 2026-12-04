// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static ncnn::Mat priorbox_values(const float* values, int count)
{
    ncnn::Mat m(count);
    for (int i = 0; i < count; i++)
        m[i] = values[i];
    return m;
}

static void perf_priorbox_caffe(const char* label, int w, int h, int image_w, int image_h,
                                const float* min_values, int min_count,
                                const float* max_values, int max_count,
                                const float* aspect_values, int aspect_count,
                                const float* variances, int flip, int clip,
                                float step_w, float step_h, float offset,
                                int step_mmdetection, int center_mmdetection)
{
    ncnn::ParamDict pd;
    pd.set(0, priorbox_values(min_values, min_count));
    pd.set(1, priorbox_values(max_values, max_count));
    pd.set(2, priorbox_values(aspect_values, aspect_count));
    pd.set(3, variances[0]);
    pd.set(4, variances[1]);
    pd.set(5, variances[2]);
    pd.set(6, variances[3]);
    pd.set(7, flip);
    pd.set(8, clip);
    pd.set(9, -233);
    pd.set(10, -233);
    pd.set(11, step_w);
    pd.set(12, step_h);
    pd.set(13, offset);
    pd.set(14, step_mmdetection);
    pd.set(15, center_mmdetection);

    std::vector<ncnn::Mat> weights(0);
    std::vector<ncnn::Mat> inputs(2);
    inputs[0] = PerfMat(w, h, 1);
    inputs[1] = PerfMat(image_w, image_h, 1);

    perf_layer("PriorBox", pd, weights, inputs, 1,
               "%s min=%d max=%d ar=%d flip=%d clip=%d inputs=2",
               label, min_count, max_count, aspect_count, flip, clip);
}

static void perf_priorbox_mxnet(const char* label, int w, int h,
                                const float* min_values, int min_count,
                                const float* aspect_values, int aspect_count,
                                float offset, int clip)
{
    ncnn::Mat max_sizes(0);
    ncnn::ParamDict pd;
    pd.set(0, priorbox_values(min_values, min_count));
    pd.set(1, max_sizes);
    pd.set(2, priorbox_values(aspect_values, aspect_count));
    pd.set(3, 0.1f);
    pd.set(4, 0.1f);
    pd.set(5, 0.2f);
    pd.set(6, 0.2f);
    pd.set(7, 0);
    pd.set(8, clip);
    pd.set(9, -233);
    pd.set(10, -233);
    pd.set(11, -233.f);
    pd.set(12, -233.f);
    pd.set(13, offset);
    pd.set(14, 0);
    pd.set(15, 0);

    std::vector<ncnn::Mat> weights(0);
    std::vector<ncnn::Mat> inputs(1);
    inputs[0] = PerfMat(w, h, 1);

    perf_layer("PriorBox", pd, weights, inputs, 1,
               "%s min=%d ar=%d clip=%d inputs=1", label, min_count, aspect_count, clip);
}

int main()
{
    const float ssd_min[] = {30.f};
    const float ssd_max[] = {60.f};
    const float ssd_aspect[] = {2.f};
    const float default_variances[] = {0.1f, 0.1f, 0.2f, 0.2f};

    const float full_min[] = {16.f, 32.f};
    const float full_max[] = {48.f, 64.f};
    const float full_aspect[] = {2.f, 3.f};
    const float full_variances[] = {0.15f, 0.25f, 0.35f, 0.45f};

    const float mxnet_min[] = {0.15f, 0.2121f};
    const float mxnet_aspect[] = {1.f, 2.f, 0.5f, 3.f, 0.333333f};
    const float small_mxnet_min[] = {0.25f};
    const float small_mxnet_aspect[] = {1.f, 2.f, 0.5f};

    perf_priorbox_caffe("ssd300", 19, 19, 300, 300, ssd_min, 1, ssd_max, 1, ssd_aspect, 1,
                        default_variances, 1, 0, -233.f, -233.f, 0.5f, 0, 0);
    perf_priorbox_caffe("non-square", 10, 7, 128, 96, full_min, 2, full_max, 2, full_aspect, 2,
                        full_variances, 1, 1, -233.f, -233.f, 0.25f, 1, 1);
    perf_priorbox_caffe("minimum", 1, 1, 2, 3, full_min, 1, full_max, 1, full_aspect, 1,
                        full_variances, 1, 1, -233.f, -233.f, 0.5f, 0, 0);
    perf_priorbox_mxnet("mxnet", 72, 72, mxnet_min, 2, mxnet_aspect, 5, 0.5f, 0);
    perf_priorbox_mxnet("mxnet-minimum", 5, 3, small_mxnet_min, 1, small_mxnet_aspect, 3, 0.25f, 1);

    return 0;
}
