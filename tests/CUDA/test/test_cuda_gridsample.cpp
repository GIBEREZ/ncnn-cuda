// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_gridsample {

using namespace cuda_test;

extern const char layer[] = "GridSample";

static int test_cuda_gridsample(const ncnn::Mat& a, int type, int padding, int aligned)
{
    ncnn::ParamDict pd;
    pd.set(0, type);
    pd.set(1, padding);
    pd.set(2, aligned);
    pd.set(3, 0);
    const auto grid = make_input(ncnn::Mat(2, a.w + 2, a.h + 2), 1.25f);
    return test_layer(layer, pd, {}, {a, grid}, 1, "type=%d padding=%d aligned=%d", type, padding, aligned);
}

static int test_cuda_gridsample_bilinear()
{
    return 0
           || test_cuda_gridsample(RandomMat(5, 7, 3), 1, 1, 0)
           || test_cuda_gridsample(RandomMat(5, 7, 3), 1, 2, 1);
}

static int test_cuda_gridsample_nearest()
{
    return 0
           || test_cuda_gridsample(RandomMat(9, 5, 3), 2, 3, 0)
           || test_cuda_gridsample(RandomMat(9, 5, 3), 2, 1, 1);
}

static int test_cuda_gridsample_bicubic()
{
    return 0
           || test_cuda_gridsample(RandomMat(7, 5, 4), 3, 2, 0);
}

static ncnn::Mat signed_codes(ncnn::Mat a)
{
    const int size = a.w * a.h * a.d;
    for (int q = 0; q < a.c; q++)
    {
        signed char* p = static_cast<signed char*>(a.data) + q * a.cstep;
        for (int i = 0; i < size; i++)
            p[i] = q == 0 && a.c > 1 ? -128 : (signed char)(((i * 37 + q * 53) & 255) - 128);
        for (size_t i = size; i < a.cstep; i++)
            p[i] = 127;
    }
    return a;
}

static int test_grid(const ncnn::Mat& a, const ncnn::Mat& grid, int type, int padding, int aligned, int planar)
{
    ncnn::ParamDict pd;
    pd.set(0, type);
    pd.set(1, padding);
    pd.set(2, aligned);
    pd.set(3, planar);
    return test_layer(layer, pd, {}, {a, grid}, 1, "type=%d padding=%d aligned=%d planar=%d", type, padding, aligned, planar);
}

static int test_nearest_bytes()
{
    const ncnn::Mat image = signed_codes(ncnn::Mat(7, 5, 5, (size_t)1u));
    const ncnn::Mat volume = signed_codes(ncnn::Mat(5, 7, 3, 5, (size_t)1u));
    for (int planar = 0; planar < 2; planar++)
    {
        ncnn::Mat grid = planar ? RandomMat(11, 7, 2) : RandomMat(2, 11, 7);
        ncnn::Mat grid3 = planar ? RandomMat(7, 5, 3, 3) : RandomMat(3, 7, 5, 3);
        // Mix exact borders, nearest ties, and out-of-range values with arbitrary FP32 coordinates.
        const float coords[] = {-1.f, 1.f, 0.f, 0.5f, -0.5f, 1.25f, -2.25f};
        for (int i = 0; i < 7; i++)
        {
            grid[i] = coords[i];
            grid3[i] = coords[6 - i];
        }
        for (int padding = 1; padding <= 3; padding++)
        {
            for (int aligned = 0; aligned <= 1; aligned++)
            {
                if (test_grid(image, grid, 2, padding, aligned, planar)
                    || test_grid(volume, grid3, 2, padding, aligned, planar))
                    return 1;
            }
        }
    }
    const ncnn::Mat tiled = signed_codes(ncnn::Mat(55, 57, 8, (size_t)1u));
    return 0
           || test_grid(signed_codes(ncnn::Mat(1, 1, 3, (size_t)1u)), RandomMat(3, 5, 2), 2, 3, 1, 1)
           || test_grid(tiled, RandomMat(2, 57, 59), 2, 1, 1, 0)
           || test_grid(tiled, RandomMat(64, 32, 2), 2, 2, 0, 1)
           || test_grid(tiled, RandomMat(23, 89, 2), 2, 3, 0, 1);
}

static int test_float_grids()
{
    const ncnn::Mat image = RandomMat(7, 5, 5);
    const ncnn::Mat volume = RandomMat(5, 7, 3, 5);
    int result = 0;
    for (int planar = 0; planar < 2; planar++)
    {
        const auto grid = planar ? RandomMat(11, 7, 2) : RandomMat(2, 11, 7);
        const auto grid3 = planar ? RandomMat(7, 5, 3, 3) : RandomMat(3, 7, 5, 3);
        for (int padding = 1; padding <= 3; padding++)
        {
            for (int aligned = 0; aligned <= 1; aligned++)
            {
                for (int type = 1; type <= 3; type++)
                {
                    result |= test_grid(image, grid, type, padding, aligned, planar);
                    if (type != 3)
                        result |= test_grid(volume, grid3, type, padding, aligned, planar);
                }
            }
        }
    }
    return result;
}

int run()
{
    if (current_precision() == Precision::int8)
        return test_nearest_bytes();

    return 0
           || test_cuda_gridsample_bilinear()
           || test_cuda_gridsample_nearest()
           || test_cuda_gridsample_bicubic()
           || test_grid(RandomMat(7, 5, 5), RandomMat(11, 7, 2), 2, 2, 0, 1)
           || test_grid(RandomMat(5, 7, 3, 5), RandomMat(3, 7, 5, 3), 2, 3, 0, 0)
           || test_grid(RandomMat(5, 7, 3, 5), RandomMat(7, 5, 3, 3), 1, 1, 1, 1)
           || test_cuda_gridsample(RandomMat(55, 57, 9), 1, 1, 1)
           || test_cuda_gridsample(RandomMat(128, 128, 5), 2, 2, 0)
           || test_cuda_gridsample(RandomMat(55, 57, 8), 1, 1, 1)
           || test_cuda_gridsample(RandomMat(128, 128, 8), 2, 2, 0)
           || test_grid(RandomMat(17, 31, 4), RandomMat(64, 32, 2), 1, 3, 1, 1)
           || test_grid(RandomMat(17, 31, 4), RandomMat(23, 89, 2), 2, 2, 0, 1)
           || test_float_grids();
}

} // namespace test_cuda_gridsample
#endif // NCNN_CUDA
