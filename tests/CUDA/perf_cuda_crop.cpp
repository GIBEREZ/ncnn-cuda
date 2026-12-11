// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_crop {


static ncnn::Mat make_input(int w, int h, int c)
{
    ncnn::Mat m(w, h, c);
    for (int q = 0; q < c; q++)
    {
        float* ptr = m.channel(q);
        for (int i = 0; i < w * h; i++)
        {
            ptr[i] = (float)((q * 43 + i * 23) % 101) * 0.015625f - 0.75f;
        }
    }
    return m;
}

static ncnn::Mat make_int_array(std::initializer_list<int> values)
{
    ncnn::Mat m((int)values.size());
    int* ptr = m;
    int index = 0;
    for (int value : values)
        ptr[index++] = value;
    return m;
}

static void perf_crop_region(int w, int h, int c, int woffset, int hoffset, int coffset, int outw, int outh, int outc)
{
    ncnn::ParamDict pd;
    pd.set(0, woffset);
    pd.set(1, hoffset);
    pd.set(2, coffset);
    pd.set(3, outw);
    pd.set(4, outh);
    pd.set(5, outc);

    const std::vector<ncnn::Mat> weights;
    perf_layer("Crop", pd, weights, make_input(w, h, c), "offset=%d,%d,%d output=%d,%d,%d",
               woffset, hoffset, coffset, outw, outh, outc);
}

static void perf_crop_slice(int w, int h, int c, int axis, int start, int end)
{
    ncnn::ParamDict pd;
    pd.set(9, make_int_array({start}));
    pd.set(10, make_int_array({end}));
    pd.set(11, make_int_array({axis}));

    const std::vector<ncnn::Mat> weights;
    perf_layer("Crop", pd, weights, make_input(w, h, c), "axis=%d start=%d end=%d", axis, start, end);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        perf_crop_region(256, 128, 64, 3, 2, 1, 250, 124, 62);
        perf_crop_slice(256, 128, 64, 0, 8, 56);
        perf_crop_slice(256, 128, 64, 1, 16, 112);
        perf_crop_slice(256, 128, 64, 2, 32, 224);
    });
}

} // namespace perf_cuda_crop

int main()
{
    return perf_cuda_crop::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
