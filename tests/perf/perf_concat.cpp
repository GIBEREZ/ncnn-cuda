// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_concat(int axis, const std::vector<ncnn::Mat>& inputs, const char* label)
{
    ncnn::ParamDict pd;
    pd.set(0, axis);

    std::vector<ncnn::Mat> weights(0);

    perf_layer("Concat", pd, weights, inputs, 1, "x%d axis=%d %s", (int)inputs.size(), axis, label);
}

static std::vector<ncnn::Mat> repeat_inputs(int count, int w, int h, int c)
{
    std::vector<ncnn::Mat> inputs(count);
    for (int i = 0; i < count; i++) inputs[i] = PerfMat(w, h, c);
    return inputs;
}

int main()
{
    {
        std::vector<ncnn::Mat> inputs(2);
        inputs[0] = PerfMat(56, 56, 64);
        inputs[1] = PerfMat(56, 56, 64);
        perf_concat(0, inputs, "existing 56x56x64");
    }
    {
        std::vector<ncnn::Mat> inputs(2);
        inputs[0] = PerfMat(28, 28, 128);
        inputs[1] = PerfMat(28, 28, 128);
        perf_concat(0, inputs, "existing 28x28x128");
    }
    {
        std::vector<ncnn::Mat> inputs(2);
        inputs[0] = PerfMat(14, 14, 256);
        inputs[1] = PerfMat(14, 14, 256);
        perf_concat(0, inputs, "existing 14x14x256");
    }
    {
        std::vector<ncnn::Mat> inputs(4);
        for (int i = 0; i < 4; i++) inputs[i] = PerfMat(56, 56, 64);
        perf_concat(0, inputs, "existing 4x56x56x64");
    }
    {
        perf_concat(0, repeat_inputs(3, 80, 80, 32), "yolov8n c2f p3");
        perf_concat(0, repeat_inputs(4, 40, 40, 64), "yolov8n c2f p4");
        perf_concat(0, repeat_inputs(3, 20, 20, 128), "yolov8n c2f p5");
    }
    {
        std::vector<ncnn::Mat> inputs(2);
        inputs[0] = PerfMat(40, 40, 64);
        inputs[1] = PerfMat(40, 40, 128);
        perf_concat(0, inputs, "yolov8n neck fusion p4");
    }
    {
        std::vector<ncnn::Mat> inputs(2);
        inputs[0] = PerfMat(20, 20, 64);
        inputs[1] = PerfMat(20, 20, 256);
        perf_concat(0, inputs, "yolov8n neck fusion p5");
    }
    {
        perf_concat(0, repeat_inputs(3, 84, 8400, 1), "yolov8n detect 2d axis0");
    }
    {
        std::vector<ncnn::Mat> inputs(3);
        inputs[0] = PerfMat(4096);
        inputs[1] = PerfMat(4096);
        inputs[2] = PerfMat(4096);
        perf_concat(0, inputs, "1d");
    }
    {
        std::vector<ncnn::Mat> inputs(2);
        inputs[0] = PerfMat(84, 8400);
        inputs[1] = PerfMat(84, 8400);
        perf_concat(1, inputs, "2d");
    }
    {
        std::vector<ncnn::Mat> inputs(2);
        inputs[0] = PerfMat(56, 56, 64);
        inputs[1] = PerfMat(56, 28, 64);
        perf_concat(1, inputs, "3d");
    }
    {
        std::vector<ncnn::Mat> inputs(2);
        inputs[0] = PerfMat(56, 56, 64);
        inputs[1] = PerfMat(28, 56, 64);
        perf_concat(2, inputs, "3d");
    }
    {
        std::vector<ncnn::Mat> inputs(2);
        inputs[0] = PerfMat(14, 14, 8, 32);
        inputs[1] = PerfMat(14, 14, 4, 32);
        perf_concat(1, inputs, "4d");
    }
    {
        std::vector<ncnn::Mat> inputs(2);
        inputs[0] = PerfMat(14, 14, 8, 32);
        inputs[1] = PerfMat(14, 7, 8, 32);
        perf_concat(2, inputs, "4d");
    }
    {
        std::vector<ncnn::Mat> inputs(2);
        inputs[0] = PerfMat(14, 14, 8, 32);
        inputs[1] = PerfMat(7, 14, 8, 32);
        perf_concat(3, inputs, "4d");
    }

    perf_concat(0, repeat_inputs(2, 40, 40, 58), "nanodet_m stage2");
    perf_concat(0, repeat_inputs(2, 20, 20, 116), "nanodet_m stage3");
    perf_concat(0, repeat_inputs(2, 10, 10, 232), "nanodet_m stage4");
    perf_concat(-3, {PerfMat(7, 5, 3), PerfMat(7, 5, 5)}, "odd channels and padded plane");
    perf_concat(0, {PerfMat(1, 1, 1), PerfMat(1, 1, 1)}, "minimum plane");

    return 0;
}
