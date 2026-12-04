// Copyright 2022 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#include "layer_type.h"

#include <limits.h>

#if NCNN_CUDA
#include <memory>
#endif

static int test_tile(const ncnn::Mat& a, int axis, int tiles)
{
    ncnn::ParamDict pd;
    pd.set(0, axis);
    pd.set(1, tiles);

    std::vector<ncnn::Mat> weights(0);

    int ret = test_layer("Tile", pd, weights, a);
    if (ret != 0)
    {
        fprintf(stderr, "test_tile failed a.dims=%d a=(%d %d %d %d) axis=%d tiles=%d\n", a.dims, a.w, a.h, a.d, a.c, axis, tiles);
    }

    return ret;
}

static std::vector<int> IntArray(int a0)
{
    std::vector<int> m(1);
    m[0] = a0;
    return m;
}

static std::vector<int> IntArray(int a0, int a1)
{
    std::vector<int> m(2);
    m[0] = a0;
    m[1] = a1;
    return m;
}

static std::vector<int> IntArray(int a0, int a1, int a2)
{
    std::vector<int> m(3);
    m[0] = a0;
    m[1] = a1;
    m[2] = a2;
    return m;
}

static std::vector<int> IntArray(int a0, int a1, int a2, int a3)
{
    std::vector<int> m(4);
    m[0] = a0;
    m[1] = a1;
    m[2] = a2;
    m[3] = a3;
    return m;
}

static void print_int_array(const std::vector<int>& a)
{
    fprintf(stderr, "[");
    for (size_t i = 0; i < a.size(); i++)
    {
        fprintf(stderr, " %d", a[i]);
    }
    fprintf(stderr, " ]");
}

static int test_tile(const ncnn::Mat& a, const std::vector<int>& repeats_array)
{
    ncnn::Mat repeats(repeats_array.size());
    {
        int* p = repeats;
        for (size_t i = 0; i < repeats_array.size(); i++)
        {
            p[i] = repeats_array[i];
        }
    }

    ncnn::ParamDict pd;
    pd.set(2, repeats);

    std::vector<ncnn::Mat> weights(0);

    int ret = test_layer("Tile", pd, weights, a);
    if (ret != 0)
    {
        fprintf(stderr, "test_tile failed a.dims=%d a=(%d %d %d %d) repeats=", a.dims, a.w, a.h, a.d, a.c);
        print_int_array(repeats_array);
        fprintf(stderr, "\n");
    }

    return ret;
}

static int test_tile_0()
{
    ncnn::Mat a = RandomMat(5, 6, 7, 24);
    ncnn::Mat b = RandomMat(7, 8, 9, 12);
    ncnn::Mat c = RandomMat(3, 4, 5, 13);

    return 0
           || test_tile(a, 0, 3)
           || test_tile(a, 1, 4)
           || test_tile(a, 2, 5)
           || test_tile(a, 3, 2)
           || test_tile(b, 0, 3)
           || test_tile(b, 1, 4)
           || test_tile(b, 2, 1)
           || test_tile(b, 3, 2)
           || test_tile(c, 0, 3)
           || test_tile(c, 0, 4)
           || test_tile(c, 1, 4)
           || test_tile(c, 2, 5)
           || test_tile(c, 3, 2)

           || test_tile(a, IntArray(3))
           || test_tile(a, IntArray(2, 4))
           || test_tile(a, IntArray(2, 2, 5))
           || test_tile(a, IntArray(3, 1, 3, 2))
           || test_tile(b, IntArray(3, 1))
           || test_tile(b, IntArray(4, 1, 4))
           || test_tile(b, IntArray(2, 2, 2, 1))
           || test_tile(b, IntArray(3, 2, 1))
           || test_tile(c, IntArray(3))
           || test_tile(c, IntArray(1, 1, 4))
           || test_tile(c, IntArray(2, 2, 5))
           || test_tile(c, IntArray(3, 2, 1, 9));
}

static int test_tile_1()
{
    ncnn::Mat a = RandomMat(5, 7, 24);
    ncnn::Mat b = RandomMat(7, 9, 12);
    ncnn::Mat c = RandomMat(3, 5, 13);

    return 0
           || test_tile(a, 0, 5)
           || test_tile(a, 1, 4)
           || test_tile(a, 2, 4)
           || test_tile(b, 0, 3)
           || test_tile(b, 1, 3)
           || test_tile(b, 2, 3)
           || test_tile(c, 0, 1)
           || test_tile(c, 0, 4)
           || test_tile(c, 1, 2)
           || test_tile(c, 2, 2)

           || test_tile(a, IntArray(5))
           || test_tile(a, IntArray(1, 4))
           || test_tile(a, IntArray(2, 1, 4))
           || test_tile(a, IntArray(1, 2, 1, 4))
           || test_tile(b, IntArray(3))
           || test_tile(b, IntArray(1, 3, 3))
           || test_tile(b, IntArray(2, 3))
           || test_tile(b, IntArray(2, 3, 3, 3))
           || test_tile(c, IntArray(1))
           || test_tile(c, IntArray(2, 1))
           || test_tile(c, IntArray(2, 2, 2))
           || test_tile(c, IntArray(2, 1, 2, 1));
}

static int test_tile_2()
{
    ncnn::Mat a = RandomMat(15, 24);
    ncnn::Mat b = RandomMat(17, 12);
    ncnn::Mat c = RandomMat(19, 13);

    return 0
           || test_tile(a, 0, 2)
           || test_tile(a, 1, 1)
           || test_tile(b, 0, 3)
           || test_tile(b, 1, 4)
           || test_tile(c, 0, 4)
           || test_tile(c, 0, 5)
           || test_tile(c, 1, 6)

           || test_tile(a, IntArray(2))
           || test_tile(a, IntArray(1, 1))
           || test_tile(a, IntArray(4, 1, 1))
           || test_tile(a, IntArray(2, 4, 4, 1))
           || test_tile(b, IntArray(3))
           || test_tile(b, IntArray(2, 4))
           || test_tile(b, IntArray(2, 4, 3, 1))
           || test_tile(b, IntArray(1, 2, 1, 4))
           || test_tile(c, IntArray(5))
           || test_tile(c, IntArray(6, 1))
           || test_tile(c, IntArray(4, 1))
           || test_tile(c, IntArray(6, 1, 6))
           || test_tile(c, IntArray(3, 2, 1, 1));
}

static int test_tile_3()
{
    ncnn::Mat a = RandomMat(128);
    ncnn::Mat b = RandomMat(124);
    ncnn::Mat c = RandomMat(127);

    return 0
           || test_tile(a, 0, 1)
           || test_tile(a, 0, 2)
           || test_tile(b, 0, 3)
           || test_tile(c, 0, 4)

           || test_tile(a, IntArray(10))
           || test_tile(a, IntArray(10, 1))
           || test_tile(a, IntArray(5, 2, 1))
           || test_tile(a, IntArray(2, 2, 2, 3))
           || test_tile(b, IntArray(2))
           || test_tile(b, IntArray(2, 2))
           || test_tile(b, IntArray(2, 2, 1))
           || test_tile(b, IntArray(4, 1, 2, 2))
           || test_tile(c, IntArray(3))
           || test_tile(c, IntArray(4, 3))
           || test_tile(c, IntArray(1))
           || test_tile(c, IntArray(1, 1))
           || test_tile(c, IntArray(1, 1, 1))
           || test_tile(c, IntArray(1, 3, 2, 2));
}

#if NCNN_CUDA
static ncnn::Mat download_tile_cuda_mat(const ncnn::CudaMat& src)
{
    ncnn::Mat dst;
    if (src.dims == 1)
        dst.create(src.w, src.elemsize);
    else if (src.dims == 2)
        dst.create(src.w, src.h, src.elemsize);
    else if (src.dims == 3)
        dst.create(src.w, src.h, src.c, src.elemsize);
    else if (src.dims == 4)
        dst.create(src.w, src.h, src.d, src.c, src.elemsize);

    if (dst.empty() || src.empty())
        return ncnn::Mat();

    if (src.dims <= 2)
    {
        const size_t size = (size_t)src.w * src.h;
        if (ncnn::cudaMemcpy(dst.data, src.gpu_data, size * src.elemsize, ncnn::cudaMemcpyDeviceToHost) != ncnn::cudaSuccess)
            return ncnn::Mat();
    }
    else
    {
        const size_t plane_size = (size_t)src.w * src.h * src.d;
        for (int q = 0; q < src.c; q++)
        {
            unsigned char* dst_ptr = (unsigned char*)dst.data + (size_t)q * dst.cstep * dst.elemsize;
            const unsigned char* src_ptr = (const unsigned char*)src.gpu_data + (size_t)q * src.cstep * src.elemsize;
            if (ncnn::cudaMemcpy(dst_ptr, src_ptr, plane_size * src.elemsize, ncnn::cudaMemcpyDeviceToHost) != ncnn::cudaSuccess)
                return ncnn::Mat();
        }
    }

    if (ncnn::cudaDeviceSynchronize() != ncnn::cudaSuccess)
        return ncnn::Mat();

    return dst;
}

static void create_tile_cuda_output_view(ncnn::CudaMat& output, const ncnn::Mat& reference, int cstep_extra)
{
    const int top_h = reference.dims >= 2 ? reference.h : 1;
    const int top_d = reference.dims >= 4 ? reference.d : 1;
    const int top_c = reference.dims >= 3 ? reference.c : 1;
    const size_t logical_plane = (size_t)reference.w * top_h * top_d;
    const size_t output_cstep = ncnn::alignSize(logical_plane * sizeof(float), 16) / sizeof(float) + cstep_extra;

    ncnn::CudaMat storage;
    storage.create((int)(output_cstep * top_c), sizeof(float));
    if (storage.empty())
        return;

    output = storage;
    output.dims = reference.dims;
    output.w = reference.w;
    output.h = top_h;
    output.d = top_d;
    output.c = top_c;
    output.cstep = output_cstep;
}

static int test_tile_cuda_direct(const ncnn::Mat& a, const ncnn::ParamDict& pd, int output_cstep_extra)
{
    std::unique_ptr<ncnn::Layer> cpu(ncnn::create_layer_naive("Tile"));
    if (!cpu)
        return -1;

    ncnn::Option cpu_opt;
    cpu_opt.use_packing_layout = false;
    cpu_opt.num_threads = 1;

    if (cpu->load_param(pd) != 0)
        return -1;

    ncnn::Mat reference;
    if (cpu->forward(a, reference, cpu_opt) != 0)
        return -1;

    std::unique_ptr<ncnn::Layer> cuda(ncnn::create_layer_cuda("Tile"));
    if (!cuda || !cuda->support_cuda || cuda->support_inplace)
        return -1;
    if (cuda->load_param(pd) != 0)
        return -1;

    ncnn::Option cuda_opt;
    cuda_opt.use_cuda = true;
    cuda_opt.use_packing_layout = false;

    ncnn::CudaMat input(a);
    if (input.empty())
        return -1;

    ncnn::CudaMat output;
    std::vector<float> output_storage;
    if (output_cstep_extra >= 0)
    {
        create_tile_cuda_output_view(output, reference, output_cstep_extra);
        if (output.empty())
            return -1;

        const int top_c = output.c;
        const size_t plane_size = (size_t)output.w * output.h * output.d;
        output_storage.resize(output.cstep * top_c, -777.0f);
        for (int q = 0; q < top_c; q++)
        {
            for (size_t i = plane_size; i < output.cstep; i++)
                output_storage[q * output.cstep + i] = 10000.0f + q * 100.0f + (float)(i - plane_size);
        }

        if (ncnn::cudaMemcpy(output.gpu_data, output_storage.data(), output_storage.size() * sizeof(float), ncnn::cudaMemcpyHostToDevice) != ncnn::cudaSuccess)
            return -1;
    }

    if (cuda->forward(input, output, cuda_opt) != 0)
        return -1;

    ncnn::Mat actual = download_tile_cuda_mat(output);
    ncnn::Mat input_after = download_tile_cuda_mat(input);
    if (actual.empty() || input_after.empty())
        return -1;

    if (CompareMat(reference, actual, 0.f) != 0)
    {
        fprintf(stderr, "test_tile_cuda_direct output mismatch a.dims=%d a=(%d %d %d %d)\n",
                a.dims, a.w, a.h, a.d, a.c);
        return -1;
    }

    if (CompareMat(a, input_after, 0.f) != 0)
    {
        fprintf(stderr, "test_tile_cuda_direct modified input a.dims=%d a=(%d %d %d %d)\n",
                a.dims, a.w, a.h, a.d, a.c);
        return -1;
    }

    if (!output_storage.empty())
    {
        std::vector<float> actual_storage(output_storage.size());
        if (ncnn::cudaMemcpy(actual_storage.data(), output.gpu_data, actual_storage.size() * sizeof(float), ncnn::cudaMemcpyDeviceToHost) != ncnn::cudaSuccess)
            return -1;

        const size_t plane_size = (size_t)output.w * output.h * output.d;
        const int input_channels = a.dims >= 3 ? a.c : 1;
        for (int q = 0; q < output.c; q++)
        {
            const int source_channel = q < input_channels ? q : q % input_channels;
            for (size_t i = plane_size; i < output.cstep; i++)
            {
                const float expected = output_storage[source_channel * output.cstep + i];
                const float value = actual_storage[q * output.cstep + i];
                if (value != expected)
                {
                    fprintf(stderr, "test_tile_cuda_direct cstep mismatch q=%d i=%zu expected=%f actual=%f\n",
                            q, i, expected, value);
                    return -1;
                }
            }
        }
    }

    return 0;
}

static int test_tile_cuda_direct_axis(const ncnn::Mat& a, int axis, int tiles, int output_cstep_extra = -1)
{
    ncnn::ParamDict pd;
    pd.set(0, axis);
    pd.set(1, tiles);
    return test_tile_cuda_direct(a, pd, output_cstep_extra);
}

static int test_tile_cuda_direct_repeats(const ncnn::Mat& a, const std::vector<int>& repeats_array, int output_cstep_extra = -1)
{
    ncnn::Mat repeats(repeats_array.size());
    int* repeats_ptr = repeats;
    for (size_t i = 0; i < repeats_array.size(); i++)
        repeats_ptr[i] = repeats_array[i];

    ncnn::ParamDict pd;
    pd.set(2, repeats);
    return test_tile_cuda_direct(a, pd, output_cstep_extra);
}

static int test_tile_cuda_direct_cases()
{
    return 0
           || test_tile_cuda_direct_axis(RandomMat(17), 0, 3)
           || test_tile_cuda_direct_axis(RandomMat(17, 9), 1, 4)
           || test_tile_cuda_direct_axis(RandomMat(5, 7, 13), 0, 3, 2)
           || test_tile_cuda_direct_axis(RandomMat(3, 4, 5, 6), 1, 2)
           || test_tile_cuda_direct_repeats(RandomMat(19), IntArray(2, 3))
           || test_tile_cuda_direct_repeats(RandomMat(7, 9, 12), IntArray(2, 2, 3))
           || test_tile_cuda_direct_repeats(RandomMat(3, 4, 5, 6), IntArray(2, 2, 2, 2))
           || test_tile_cuda_direct_repeats(RandomMat(11, 7), IntArray(1, 1))
           || test_tile_cuda_direct_repeats(RandomMat(5, 3, 3), IntArray(3), 3);
}
#endif // NCNN_CUDA

static ncnn::Mat param_int_array(int size, int value)
{
    ncnn::Mat m(size);
    int* p = m;
    for (int i = 0; i < size; i++)
        p[i] = value;

    return m;
}

#if NCNN_VALIDATION
static int test_tile_load_param()
{
    ncnn::ParamDict base;
    base.set(2, param_int_array(1, 1));
    if (test_layer_param(ncnn::LayerType::Tile, base, 0)
            || test_layer_param(ncnn::LayerType::Tile, base, 2, ncnn::Mat(0), 0))
        return -1;

    ncnn::Mat missing_data(0);
    missing_data.w = 1;

    return 0
           || test_layer_param(ncnn::LayerType::Tile, base, 2, missing_data, -1)
           || test_layer_param(ncnn::LayerType::Tile, base, 2, ncnn::Mat(1, (size_t)1u), -1)
           || test_layer_param(ncnn::LayerType::Tile, base, 2, ncnn::Mat(1, 2), -1)
           || test_layer_param(ncnn::LayerType::Tile, base, 2, 1.f, -1)
           || test_layer_param(ncnn::LayerType::Tile, base, 2, param_int_array(5, 1), -1)
           || test_layer_param(ncnn::LayerType::Tile, base, 2, param_int_array(1, INT_MIN), -1);
}

static int test_tile_load_param_axis()
{
    ncnn::ParamDict base;
    for (int i = 0; i <= 3; i++)
    {
        if (test_layer_param(ncnn::LayerType::Tile, base, 0, i, 0) != 0)
            return -1;
    }

    ncnn::ParamDict empty = base;
    empty.set(2, ncnn::Mat(0));
    // repeats overrides axis
    ncnn::ParamDict repeats = base;
    repeats.set(2, param_int_array(1, 1));

    const int invalid[] = {-1, 4, INT_MIN, INT_MAX};
    for (int i = 0; i < 4; i++)
    {
        int ret = 0
                  || test_layer_param(ncnn::LayerType::Tile, base, 0, invalid[i], -1)
                  || test_layer_param(ncnn::LayerType::Tile, empty, 0, invalid[i], -1)
                  || test_layer_param(ncnn::LayerType::Tile, repeats, 0, invalid[i], 0);
        if (ret != 0)
            return ret;
    }

    return 0;
}
#endif // NCNN_VALIDATION

int main()
{
    SRAND(7767517);

    return 0
           || test_tile_0()
           || test_tile_1()
           || test_tile_2()
           || test_tile_3()
#if NCNN_CUDA
           || test_tile_cuda_direct_cases()
#endif // NCNN_CUDA
#if NCNN_VALIDATION
           || test_tile_load_param()
           || test_tile_load_param_axis()
#endif // NCNN_VALIDATION
           ;
}
