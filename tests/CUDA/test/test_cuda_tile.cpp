// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_tile {

using namespace cuda_test;

extern const char layer[] = "Tile";

static int test_cuda_tile(const ncnn::Mat& a, int axis, int tiles)
{
    ncnn::ParamDict pd;
    pd.set(0, axis);
    pd.set(1, tiles);
    return test_layer(layer, pd, {}, a, "axis=%d tiles=%d", axis, tiles);
}

static int test_cuda_tile(const ncnn::Mat& a, const ncnn::Mat& repeats)
{
    ncnn::ParamDict pd;
    pd.set(2, repeats);

    std::string values;
    const int* sizes = repeats;
    for (int i = 0; i < repeats.w; ++i)
    {
        if (i) values += ",";
        values += std::to_string(sizes[i]);
    }
    return test_layer(layer, pd, {}, a, "repeats=[%s]", values.c_str());
}

static int test_cuda_tile_1d()
{
    ncnn::Mat a = RandomMat(15);
    ncnn::Mat b = RandomMat(17);
    ncnn::Mat c = RandomMat(19);

    return 0
           || test_cuda_tile(a, 0, 1)
           || test_cuda_tile(a, 0, 2)
           || test_cuda_tile(b, 0, 3)
           || test_cuda_tile(c, 0, 5)

           || test_cuda_tile(a, IntArray(1))
           || test_cuda_tile(a, IntArray(2, 3))
           || test_cuda_tile(a, IntArray(1, 2, 1))
           || test_cuda_tile(b, IntArray(2, 3, 1, 2))
           || test_cuda_tile(c, IntArray(3))
           || test_cuda_tile(c, IntArray(1, 2, 3, 1));
}

static int test_cuda_tile_2d()
{
    ncnn::Mat a = RandomMat(15, 24);
    ncnn::Mat b = RandomMat(17, 12);
    ncnn::Mat c = RandomMat(19, 13);

    return 0
           || test_cuda_tile(a, 0, 2)
           || test_cuda_tile(a, 1, 1)
           || test_cuda_tile(b, 0, 3)
           || test_cuda_tile(b, 1, 4)
           || test_cuda_tile(c, 0, 4)
           || test_cuda_tile(c, 0, 5)
           || test_cuda_tile(c, 1, 6)

           || test_cuda_tile(a, IntArray(2))
           || test_cuda_tile(a, IntArray(1, 1))
           || test_cuda_tile(a, IntArray(4, 1, 1))
           || test_cuda_tile(a, IntArray(2, 4, 4, 1))
           || test_cuda_tile(b, IntArray(3))
           || test_cuda_tile(b, IntArray(2, 4))
           || test_cuda_tile(b, IntArray(2, 4, 3, 1))
           || test_cuda_tile(b, IntArray(1, 2, 1, 4))
           || test_cuda_tile(c, IntArray(5))
           || test_cuda_tile(c, IntArray(6, 1))
           || test_cuda_tile(c, IntArray(4, 1))
           || test_cuda_tile(c, IntArray(6, 1, 6))
           || test_cuda_tile(c, IntArray(3, 2, 1, 1));
}

static int test_cuda_tile_3d()
{
    ncnn::Mat a = RandomMat(5, 7, 24);
    ncnn::Mat b = RandomMat(7, 9, 12);
    ncnn::Mat c = RandomMat(3, 5, 13);

    return 0
           || test_cuda_tile(a, 0, 5)
           || test_cuda_tile(a, 1, 4)
           || test_cuda_tile(a, 2, 4)
           || test_cuda_tile(b, 0, 3)
           || test_cuda_tile(b, 1, 3)
           || test_cuda_tile(b, 2, 3)
           || test_cuda_tile(c, 0, 1)
           || test_cuda_tile(c, 0, 4)
           || test_cuda_tile(c, 1, 2)
           || test_cuda_tile(c, 2, 2)

           || test_cuda_tile(a, IntArray(5))
           || test_cuda_tile(a, IntArray(1, 4))
           || test_cuda_tile(a, IntArray(2, 1, 4))
           || test_cuda_tile(a, IntArray(1, 2, 1, 4))
           || test_cuda_tile(b, IntArray(3))
           || test_cuda_tile(b, IntArray(1, 3, 3))
           || test_cuda_tile(b, IntArray(2, 3))
           || test_cuda_tile(b, IntArray(2, 3, 3, 3))
           || test_cuda_tile(c, IntArray(1))
           || test_cuda_tile(c, IntArray(2, 1))
           || test_cuda_tile(c, IntArray(2, 2, 2))
           || test_cuda_tile(c, IntArray(2, 1, 2, 1));
}

static int test_cuda_tile_4d()
{
    ncnn::Mat a = RandomMat(5, 6, 7, 24);
    ncnn::Mat b = RandomMat(7, 8, 9, 12);
    ncnn::Mat c = RandomMat(3, 4, 5, 13);

    return 0
           || test_cuda_tile(a, 0, 3)
           || test_cuda_tile(a, 1, 4)
           || test_cuda_tile(a, 2, 5)
           || test_cuda_tile(a, 3, 2)
           || test_cuda_tile(b, 0, 3)
           || test_cuda_tile(b, 1, 4)
           || test_cuda_tile(b, 2, 1)
           || test_cuda_tile(b, 3, 2)
           || test_cuda_tile(c, 0, 3)
           || test_cuda_tile(c, 0, 4)
           || test_cuda_tile(c, 1, 4)
           || test_cuda_tile(c, 2, 5)
           || test_cuda_tile(c, 3, 2)

           || test_cuda_tile(a, IntArray(3))
           || test_cuda_tile(a, IntArray(2, 4))
           || test_cuda_tile(a, IntArray(2, 2, 5))
           || test_cuda_tile(a, IntArray(3, 1, 3, 2))
           || test_cuda_tile(b, IntArray(3, 1))
           || test_cuda_tile(b, IntArray(4, 1, 4))
           || test_cuda_tile(b, IntArray(2, 2, 2, 1))
           || test_cuda_tile(b, IntArray(3, 2, 1))
           || test_cuda_tile(c, IntArray(3))
           || test_cuda_tile(c, IntArray(1, 1, 4))
           || test_cuda_tile(c, IntArray(2, 2, 5))
           || test_cuda_tile(c, IntArray(3, 2, 1, 9));
}

int run()
{
    return 0
           || test_cuda_tile_1d()
           || test_cuda_tile_2d()
           || test_cuda_tile_3d()
           || test_cuda_tile_4d()
           || test_cuda_tile(RandomMat(1), 0, 3)
           || test_cuda_tile(make_input(ncnn::Mat(17, 9, 5), 127.f), IntArray(2, 3, 2))
           || test_cuda_tile(RandomMat(16, 9, 3), IntArray(1, 2, 3))
           || test_cuda_tile(RandomMat(28, 4, 3), 2, 3)
           || test_cuda_tile(RandomMat(34, 8, 3), 2, 2)
           || test_cuda_tile(RandomMat(3, 1, 1), IntArray(65536, 2, 1));
}

} // namespace test_cuda_tile
#endif // NCNN_CUDA
