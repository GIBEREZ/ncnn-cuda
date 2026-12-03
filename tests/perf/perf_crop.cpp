// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static void perf_crop_static(const ncnn::Mat& input, int woffset, int hoffset, int doffset, int coffset,
                             int outw, int outh, int outd, int outc, const char* label)
{
    ncnn::ParamDict pd;
    pd.set(0, woffset);
    pd.set(1, hoffset);
    pd.set(13, doffset);
    pd.set(2, coffset);
    pd.set(3, outw);
    pd.set(4, outh);
    pd.set(14, outd);
    pd.set(5, outc);

    perf_layer("Crop", pd, std::vector<ncnn::Mat>(), input,
               "woffset=%d hoffset=%d doffset=%d coffset=%d out=%dx%dx%dx%d %s",
               woffset, hoffset, doffset, coffset, outw, outh, outd, outc, label);
}

static void perf_crop_expression(const std::vector<ncnn::Mat>& inputs, const char* starts_expr, const char* ends_expr,
                                 const char* axes_expr, const char* label)
{
    ncnn::ParamDict pd;
    pd.set(19, std::string(starts_expr));
    pd.set(20, std::string(ends_expr));
    pd.set(21, std::string(axes_expr));

    perf_layer("Crop", pd, std::vector<ncnn::Mat>(), inputs, 1,
               "starts=%s ends=%s axes=%s %s", starts_expr, ends_expr, axes_expr, label);
}

int main()
{
    {
        std::vector<ncnn::Mat> inputs(3);
        inputs[0] = PerfMat(5376, 4096);
        inputs[1] = PerfMat(5120, 512);
        inputs[2] = PerfMat(96, 2048);
        perf_crop_expression(inputs, "1h", "+(1h,2h)", "0", "dit video rows");
    }

    {
        std::vector<ncnn::Mat> inputs(2);
        inputs[0] = PerfMat(3072, 2048);
        inputs[1] = PerfMat(48, 1536);
        perf_crop_expression(inputs, "0", "1h", "0", "video decoder latent rows");
    }

    perf_crop_static(PerfMat(512, 513), 3, 5, 0, 0, 503, 491, 1, 1, "2d partial rows");
    perf_crop_static(PerfMat(96, 96, 64), 8, 4, 0, 5, 80, 88, 1, 48, "3d channels and rows");
    perf_crop_static(PerfMat(32, 32, 16, 24), 3, 5, 2, 4, 27, 25, 11, 18, "4d all axes");
    perf_crop_static(PerfMat(1048576), 13, 0, 0, 0, 1048551, 1, 1, 1, "1d");

    return 0;
}
