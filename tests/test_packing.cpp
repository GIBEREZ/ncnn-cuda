// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#include "layer_type.h"

#include <limits.h>

static int packing_cpu_naive(const ncnn::Mat& a, ncnn::Mat& b, int out_elempack, int use_padding = 0)
{
    ncnn::ParamDict pd;
    pd.set(0, out_elempack);
    pd.set(1, use_padding);

    std::vector<ncnn::Mat> weights(0);

    ncnn::Option opt;
    opt.num_threads = 1;

    ncnn::Layer* op = ncnn::create_layer_naive("Packing");

    op->load_param(pd);

    ncnn::ModelBinFromMatArray mb(weights.data());

    op->load_model(mb);

    op->create_pipeline(opt);

    op->forward(a, b, opt);

    op->destroy_pipeline(opt);

    delete op;

    return 0;
}

#if NCNN_CUDA
static int packing_collect_valid_scalars(const ncnn::Mat& m, int valid_count, std::vector<float>& values)
{
    values.clear();
    if (m.dims == 1)
    {
        const int valid = valid_count;
        for (int i = 0; i < valid; i++)
            values.push_back(((const float*)m.data)[i]);
        return 0;
    }

    if (m.dims == 2)
    {
        const int valid_rows = valid_count;
        for (int y = 0; y < valid_rows; y++)
        {
            const int packed_y = y / m.elempack;
            const int lane = y % m.elempack;
            for (int x = 0; x < m.w; x++)
            {
                const unsigned char* ptr = (const unsigned char*)m.row(packed_y) + (size_t)x * m.elemsize + (size_t)lane * 4u;
                values.push_back(*(const float*)ptr);
            }
        }
        return 0;
    }

    if (m.dims == 3 || m.dims == 4)
    {
        const int spatial = m.w * m.h * m.d;
        const int valid_scalar_channels = valid_count;
        for (int channel = 0; channel < valid_scalar_channels; channel++)
        {
            const int packed_channel = channel / m.elempack;
            const int lane = channel % m.elempack;
            const unsigned char* channel_ptr = (const unsigned char*)m.channel(packed_channel);
            for (int i = 0; i < spatial; i++)
            {
                const unsigned char* ptr = channel_ptr + (size_t)i * m.elemsize + (size_t)lane * 4u;
                values.push_back(*(const float*)ptr);
            }
        }
        return 0;
    }

    return -1;
}

static int test_packing_cuda_fp32(const ncnn::Mat& a, int in_elempack, int out_elempack, int use_padding)
{
    ncnn::Mat ap;
    packing_cpu_naive(a, ap, in_elempack, use_padding);

    ncnn::Mat expected;
    packing_cpu_naive(ap, expected, out_elempack, use_padding);

    ncnn::ParamDict pd;
    pd.set(0, out_elempack);
    pd.set(1, use_padding);

    ncnn::Layer* op = ncnn::create_layer_cuda(ncnn::LayerType::Packing);
    if (!op)
        return -1;

    if (op->load_param(pd) != 0 || !op->support_cuda)
    {
        delete op;
        return -1;
    }

    ncnn::CudaMat a_cuda(ap);
    ncnn::CudaMat d_cuda;
    ncnn::Option opt;
    opt.use_cuda = true;
    opt.use_packing_layout = false;
    const int ret = op->forward(a_cuda, d_cuda, opt);
    delete op;

    if (ret != 0)
        return ret;

    const int actual_elempack = (int)(d_cuda.elemsize / 4u);
    ncnn::Mat actual;
    if (d_cuda.dims == 1) actual.create(d_cuda.w, d_cuda.elemsize, actual_elempack);
    if (d_cuda.dims == 2) actual.create(d_cuda.w, d_cuda.h, d_cuda.elemsize, actual_elempack);
    if (d_cuda.dims == 3) actual.create(d_cuda.w, d_cuda.h, d_cuda.c, d_cuda.elemsize, actual_elempack);
    if (d_cuda.dims == 4) actual.create(d_cuda.w, d_cuda.h, d_cuda.d, d_cuda.c, d_cuda.elemsize, actual_elempack);
    if (actual.empty())
        return -100;

    if (ncnn::cudaMemcpy(actual.data, d_cuda.gpu_data, actual.total() * actual.elemsize, ncnn::cudaMemcpyDeviceToHost) != ncnn::cudaSuccess)
        return -1;

    if (actual.dims != expected.dims || actual.w != expected.w || actual.h != expected.h || actual.d != expected.d
        || actual.c != expected.c || actual.elemsize != expected.elemsize || actual.elempack != expected.elempack)
    {
        fprintf(stderr, "test_packing_cuda_fp32 shape failed a.dims=%d a=(%d %d %d %d) in_elempack=%d out_elempack=%d use_padding=%d\n",
                a.dims, a.w, a.h, a.d, a.c, in_elempack, out_elempack, use_padding);
        return -1;
    }

    std::vector<float> expected_values;
    std::vector<float> actual_values;
    const int valid_count = a.dims == 1 ? a.w : (a.dims == 2 ? a.h : a.c);
    if (packing_collect_valid_scalars(expected, valid_count, expected_values) != 0
        || packing_collect_valid_scalars(actual, valid_count, actual_values) != 0
        || expected_values.size() != actual_values.size())
        return -1;

    for (size_t i = 0; i < expected_values.size(); i++)
    {
        if (expected_values[i] != actual_values[i])
        {
            fprintf(stderr, "test_packing_cuda_fp32 failed a.dims=%d a=(%d %d %d %d) in_elempack=%d out_elempack=%d use_padding=%d index=%zu expected=%f actual=%f\n",
                    a.dims, a.w, a.h, a.d, a.c, in_elempack, out_elempack, use_padding, i, expected_values[i], actual_values[i]);
            return -1;
        }
    }

    return 0;
}

static int test_packing_cuda(const ncnn::Mat& a)
{
    return 0
           || test_packing_cuda_fp32(a, 4, 4, 0)
           || test_packing_cuda_fp32(a, 4, 4, 1)
           || test_packing_cuda_fp32(a, 1, 4, 1)
           || test_packing_cuda_fp32(a, 4, 1, 0)
           || test_packing_cuda_fp32(a, 1, 3, 1)
           || test_packing_cuda_fp32(a, 3, 1, 0)
           || test_packing_cuda_fp32(a, 2, 5, 1)
           || test_packing_cuda_fp32(a, 5, 2, 0)
           || test_packing_cuda_fp32(a, 4, 8, 1)
           || test_packing_cuda_fp32(a, 8, 4, 0)
           || test_packing_cuda_fp32(a, 1, 16, 1)
           || test_packing_cuda_fp32(a, 16, 1, 0);
}

static int test_packing_cuda_cast_guard()
{
    ncnn::ParamDict pd;
    pd.set(0, 1);
    pd.set(2, 1);
    pd.set(3, 5);

    ncnn::Layer* op = ncnn::create_layer_cuda(ncnn::LayerType::Packing);
    if (!op)
        return -1;

    const int ret = op->load_param(pd);
    const bool support_cuda = op->support_cuda;
    delete op;

    if (ret != 0 || support_cuda)
    {
        fprintf(stderr, "test_packing_cuda_cast_guard failed ret=%d support_cuda=%d\n", ret, support_cuda);
        return -1;
    }
    return 0;
}

static int test_packing_cuda_h3_shapes()
{
    // Packed rows corresponding to 14430, 6630 and 414 logical feature rows.
    return 0
           || test_packing_cuda_fp32(RandomMat(5376, 3608), 4, 1, 0)
           || test_packing_cuda_fp32(RandomMat(5376, 1658), 4, 1, 0)
           || test_packing_cuda_fp32(RandomMat(5376, 104), 4, 1, 0);
}
#endif // NCNN_CUDA

static int test_packing_cpu_fp32(const ncnn::Mat& a, int in_elempack, int out_elempack)
{
    ncnn::ParamDict pd;
    pd.set(0, out_elempack);

    std::vector<ncnn::Mat> weights(0);

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = false;
    opt.use_int8_inference = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_packing_layout = false;

    ncnn::Layer* op = ncnn::create_layer_cpu("Packing");

    op->load_param(pd);

    ncnn::ModelBinFromMatArray mb(weights.data());

    op->load_model(mb);

    op->create_pipeline(opt);

    ncnn::Mat ap;
    ncnn::convert_packing(a, ap, in_elempack, opt);

    ncnn::Mat b;
    packing_cpu_naive(ap, b, out_elempack);

    ncnn::Mat c;
    op->forward(ap, c, opt);

    op->destroy_pipeline(opt);

    delete op;

    if (CompareMat(b, c, 0.001) != 0)
    {
        fprintf(stderr, "test_packing_cpu_fp32 failed a.dims=%d a=(%d %d %d %d) in_elempack=%d out_elempack=%d\n", a.dims, a.w, a.h, a.d, a.c, in_elempack, out_elempack);
        return -1;
    }

    return 0;
}

static int test_packing_cpu_fp16(const ncnn::Mat& a, int in_elempack, int out_elempack)
{
    ncnn::ParamDict pd;
    pd.set(0, out_elempack);

    std::vector<ncnn::Mat> weights(0);

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = false;
    opt.use_int8_inference = false;
    opt.use_fp16_storage = true;
    opt.use_fp16_arithmetic = true;
    opt.use_packing_layout = false;

    ncnn::Layer* op = ncnn::create_layer_cpu("Packing");

    if (!op->support_fp16_storage)
    {
        delete op;
        return 0;
    }

    op->load_param(pd);

    ncnn::ModelBinFromMatArray mb(weights.data());

    op->load_model(mb);

    op->create_pipeline(opt);

    ncnn::Mat a16;
    ncnn::cast_float32_to_float16(a, a16, opt);

    ncnn::Mat ap;
    ncnn::convert_packing(a16, ap, in_elempack, opt);

    ncnn::Mat b;
    packing_cpu_naive(ap, b, out_elempack);

    ncnn::Mat c;
    op->forward(ap, c, opt);

    op->destroy_pipeline(opt);

    delete op;

    ncnn::Mat c32;
    ncnn::cast_float16_to_float32(c, c32, opt);

    if (CompareMat(b, c32, 0.001) != 0)
    {
        fprintf(stderr, "test_packing_cpu_fp16 failed a.dims=%d a=(%d %d %d %d) in_elempack=%d out_elempack=%d\n", a.dims, a.w, a.h, a.d, a.c, in_elempack, out_elempack);
        return -1;
    }

    return 0;
}

static int test_packing_cpu_int8(const ncnn::Mat& a, int in_elempack, int out_elempack)
{
    ncnn::ParamDict pd;
    pd.set(0, out_elempack);

    std::vector<ncnn::Mat> weights(0);

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = false;
    opt.use_int8_inference = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_packing_layout = false;

    ncnn::Layer* op = ncnn::create_layer_cpu("Packing");

    op->load_param(pd);

    ncnn::ModelBinFromMatArray mb(weights.data());

    op->load_model(mb);

    op->create_pipeline(opt);

    ncnn::Mat a8;
    if (a.dims == 1) a8 = RandomS8Mat(a.w);
    if (a.dims == 2) a8 = RandomS8Mat(a.w, a.h);
    if (a.dims == 3) a8 = RandomS8Mat(a.w, a.h, a.c);
    if (a.dims == 4) a8 = RandomS8Mat(a.w, a.h, a.d, a.c);

    ncnn::Mat ap;
    ncnn::convert_packing(a8, ap, in_elempack, opt);

    ncnn::Mat b;
    packing_cpu_naive(ap, b, out_elempack);

    ncnn::Mat c;
    op->forward(ap, c, opt);

    op->destroy_pipeline(opt);

    delete op;

    ncnn::Mat b32;
    ncnn::cast_int8_to_float32(b, b32, opt);

    ncnn::Mat c32;
    ncnn::cast_int8_to_float32(c, c32, opt);

    if (CompareMat(b32, c32, 0.001) != 0)
    {
        fprintf(stderr, "test_packing_cpu_int8 failed a.dims=%d a=(%d %d %d %d) in_elempack=%d out_elempack=%d\n", a.dims, a.w, a.h, a.d, a.c, in_elempack, out_elempack);
        return -1;
    }

    return 0;
}

static int test_packing_cpu(const ncnn::Mat& a, int in_elempack, int out_elempack)
{
    return 0
           || test_packing_cpu_fp32(a, in_elempack, out_elempack)
           || test_packing_cpu_fp16(a, in_elempack, out_elempack)
           || test_packing_cpu_int8(a, in_elempack, out_elempack);
}

#if NCNN_VULKAN
static int test_packing_gpu(const ncnn::Mat& a, int in_elempack, int out_elempack, int cast_type)
{
    ncnn::ParamDict pd;
    pd.set(0, out_elempack);
    pd.set(2, cast_type); // cast_type_from
    pd.set(3, cast_type); // cast_type_to

    std::vector<ncnn::Mat> weights(0);

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = true;
    opt.use_int8_inference = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = cast_type == 5; // bfloat16
    opt.use_bf16_storage = false;
    opt.use_int8_storage = false;
    opt.use_int8_arithmetic = false;
    opt.use_packing_layout = true;

    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();

    ncnn::VkAllocator* blob_vkallocator = vkdev->acquire_blob_allocator();
    ncnn::VkAllocator* staging_vkallocator = vkdev->acquire_staging_allocator();

    opt.blob_vkallocator = blob_vkallocator;
    opt.workspace_vkallocator = blob_vkallocator;
    opt.staging_vkallocator = staging_vkallocator;

    if (!vkdev->info.support_fp16_packed()) opt.use_fp16_packed = false;
    if (!vkdev->info.support_fp16_storage()) opt.use_fp16_storage = false;

    ncnn::Layer* op = ncnn::create_layer_vulkan("Packing");

    op->vkdev = vkdev;

    op->load_param(pd);

    ncnn::ModelBinFromMatArray mb(weights.data());

    op->load_model(mb);

    op->create_pipeline(opt);

    ncnn::Mat a_cast = a;
    if (cast_type == 5)
        ncnn::cast_float32_to_bfloat16(a, a_cast, opt);

    ncnn::Mat ap;
    ncnn::convert_packing(a_cast, ap, in_elempack, opt);

    ncnn::Mat b;
    packing_cpu_naive(ap, b, out_elempack);

    ncnn::Mat d;

    // forward
    ncnn::VkCompute cmd(vkdev);

    // upload
    ncnn::VkMat a_gpu;
    cmd.record_clone(ap, a_gpu, opt);

    ncnn::VkMat d_gpu;
    op->forward(a_gpu, d_gpu, cmd, opt);

    // download
    cmd.record_clone(d_gpu, d, opt);

    cmd.submit_and_wait();

    op->destroy_pipeline(opt);

    delete op;

    vkdev->reclaim_blob_allocator(blob_vkallocator);
    vkdev->reclaim_staging_allocator(staging_vkallocator);

    if (cast_type == 5)
    {
        ncnn::Mat b32;
        ncnn::Mat d32;
        ncnn::cast_bfloat16_to_float32(b, b32, opt);
        ncnn::cast_bfloat16_to_float32(d, d32, opt);
        b = b32;
        d = d32;
    }

    if (CompareMat(b, d, cast_type == 5 ? 0.f : 0.001f) != 0)
    {
        fprintf(stderr, "test_packing_gpu failed a.dims=%d a=(%d %d %d %d) in_elempack=%d out_elempack=%d cast_type=%d\n", a.dims, a.w, a.h, a.d, a.c, in_elempack, out_elempack, cast_type);
        return -1;
    }

    return 0;
}

static int test_packing_gpu_int8(const ncnn::Mat& a, int in_elempack, int out_elempack)
{
    ncnn::ParamDict pd;
    pd.set(0, out_elempack);
    pd.set(2, 4); // cast_type_from
    pd.set(3, 4); // cast_type_to

    std::vector<ncnn::Mat> weights(0);

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_vulkan_compute = true;
    opt.use_int8_inference = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_int8_storage = false;
    opt.use_int8_arithmetic = false;
    opt.use_packing_layout = true;

    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();

    ncnn::VkAllocator* blob_vkallocator = vkdev->acquire_blob_allocator();
    ncnn::VkAllocator* staging_vkallocator = vkdev->acquire_staging_allocator();

    opt.blob_vkallocator = blob_vkallocator;
    opt.workspace_vkallocator = blob_vkallocator;
    opt.staging_vkallocator = staging_vkallocator;

    if (!vkdev->info.support_int8_packed()) opt.use_int8_packed = false;
    if (!vkdev->info.support_int8_storage()) opt.use_int8_storage = false;

    ncnn::Layer* op = ncnn::create_layer_vulkan("Packing");

    op->vkdev = vkdev;

    op->load_param(pd);

    ncnn::ModelBinFromMatArray mb(weights.data());

    op->load_model(mb);

    op->create_pipeline(opt);

    ncnn::Mat a8;
    if (a.dims == 1) a8 = RandomS8Mat(a.w);
    if (a.dims == 2) a8 = RandomS8Mat(a.w, a.h);
    if (a.dims == 3) a8 = RandomS8Mat(a.w, a.h, a.c);
    if (a.dims == 4) a8 = RandomS8Mat(a.w, a.h, a.d, a.c);

    ncnn::Mat ap;
    ncnn::convert_packing(a8, ap, in_elempack, opt);

    ncnn::Mat b;
    packing_cpu_naive(ap, b, out_elempack);

    ncnn::Mat c;

    // forward
    ncnn::VkCompute cmd(vkdev);

    // upload
    ncnn::VkMat a_gpu;
    cmd.record_clone(ap, a_gpu, opt);

    ncnn::VkMat c_gpu;
    op->forward(a_gpu, c_gpu, cmd, opt);

    // download
    cmd.record_clone(c_gpu, c, opt);

    cmd.submit_and_wait();

    op->destroy_pipeline(opt);

    delete op;

    ncnn::Mat b32;
    ncnn::cast_int8_to_float32(b, b32, opt);

    ncnn::Mat c32;
    ncnn::cast_int8_to_float32(c, c32, opt);

    if (CompareMat(b32, c32, 0.001) != 0)
    {
        fprintf(stderr, "test_packing_gpu_int8 failed a.dims=%d a=(%d %d %d %d) in_elempack=%d out_elempack=%d\n", a.dims, a.w, a.h, a.d, a.c, in_elempack, out_elempack);
        return -1;
    }

    return 0;
}

static int test_packing_gpu(const ncnn::Mat& a, int in_elempack, int out_elempack)
{
    return 0
           || test_packing_gpu(a, in_elempack, out_elempack, 1)
           || test_packing_gpu(a, in_elempack, out_elempack, 5)
           || test_packing_gpu_int8(a, in_elempack, out_elempack);
}
#endif

static int test_packing_cpu(const ncnn::Mat& a)
{
    return 0
           || test_packing_cpu(a, 1, 1)
           || test_packing_cpu(a, 4, 4)
           || test_packing_cpu(a, 4, 8)
           || test_packing_cpu(a, 1, 4)
           || test_packing_cpu(a, 4, 1)
           || test_packing_cpu(a, 1, 8)
           || test_packing_cpu(a, 8, 1)
           || test_packing_cpu(a, 4, 8)
           || test_packing_cpu(a, 8, 4)
           || test_packing_cpu(a, 1, 16)
           || test_packing_cpu(a, 16, 1)
           || test_packing_cpu(a, 4, 16)
           || test_packing_cpu(a, 16, 4)
           || test_packing_cpu(a, 8, 16)
           || test_packing_cpu(a, 16, 8);
}

#if NCNN_VULKAN
static int test_packing_gpu(const ncnn::Mat& a)
{
    return 0
           || test_packing_gpu(a, 1, 1)
           || test_packing_gpu(a, 4, 4)
           || test_packing_gpu(a, 1, 4)
           || test_packing_gpu(a, 4, 1);
}
#endif // NCNN_VULKAN

static int test_packing_0()
{
    ncnn::Mat a = RandomMat(9, 7, 10, 16);
    ncnn::Mat b = RandomMat(9, 7, 10, 3);

    return 0
           || test_packing_cpu(a)
           || test_packing_cpu(b)
#if NCNN_CUDA
           || test_packing_cuda(a)
           || test_packing_cuda(b)
#endif // NCNN_CUDA
#if NCNN_VULKAN
           || test_packing_gpu(a)
#endif
           ;
}

static int test_packing_1()
{
    ncnn::Mat a = RandomMat(9, 10, 16);
    ncnn::Mat b = RandomMat(9, 10, 3);

    return 0
           || test_packing_cpu(a)
           || test_packing_cpu(b)
#if NCNN_CUDA
           || test_packing_cuda(a)
           || test_packing_cuda(b)
#endif // NCNN_CUDA
#if NCNN_VULKAN
           || test_packing_gpu(a)
#endif
           ;
}

static int test_packing_2()
{
    ncnn::Mat a = RandomMat(19, 16);

    return 0
           || test_packing_cpu(a)
#if NCNN_CUDA
           || test_packing_cuda(a)
#endif // NCNN_CUDA
#if NCNN_VULKAN
           || test_packing_gpu(a)
#endif
           ;
}

static int test_packing_3()
{
    ncnn::Mat a = RandomMat(80);

    return 0
           || test_packing_cpu(a)
#if NCNN_CUDA
           || test_packing_cuda(a)
#endif // NCNN_CUDA
#if NCNN_VULKAN
           || test_packing_gpu(a)
#endif
           ;
}

static int test_packing_int8()
{
    return 0
           || test_packing_cpu_int8(ncnn::Mat(17, 64), 1, 32)
           || test_packing_cpu_int8(ncnn::Mat(17, 64), 32, 1)
           || test_packing_cpu_int8(ncnn::Mat(9, 7, 64), 1, 32)
           || test_packing_cpu_int8(ncnn::Mat(9, 7, 64), 32, 1)
           || test_packing_cpu_int8(ncnn::Mat(3, 5, 7, 64), 1, 32)
           || test_packing_cpu_int8(ncnn::Mat(3, 5, 7, 64), 32, 1)
           || test_packing_cpu_int8(ncnn::Mat(17, 128), 1, 64)
           || test_packing_cpu_int8(ncnn::Mat(17, 128), 64, 1)
           || test_packing_cpu_int8(ncnn::Mat(9, 7, 128), 1, 64)
           || test_packing_cpu_int8(ncnn::Mat(9, 7, 128), 64, 1)
           || test_packing_cpu_int8(ncnn::Mat(3, 5, 7, 128), 1, 64)
           || test_packing_cpu_int8(ncnn::Mat(3, 5, 7, 128), 64, 1);
}

static int test_packing_boundaries()
{
    return 0
#if NCNN_CUDA
           || test_packing_cuda_fp32(RandomMat(17), 1, 4, 1)
           || test_packing_cuda_fp32(RandomMat(17), 4, 1, 1)
           || test_packing_cuda_fp32(RandomMat(17, 17), 1, 4, 1)
           || test_packing_cuda_fp32(RandomMat(17, 17), 4, 1, 1)
           || test_packing_cuda_fp32(RandomMat(9, 7, 5), 1, 4, 1)
           || test_packing_cuda_fp32(RandomMat(9, 7, 5), 4, 1, 1)
           || test_packing_cuda_fp32(RandomMat(17, 17), 1, 4, 0)
           || test_packing_cuda_fp32(RandomMat(9, 7, 5), 1, 4, 0)
           || test_packing_cuda_fp32(RandomMat(9, 7, 3, 5), 1, 4, 0)
           || test_packing_cuda_fp32(RandomMat(3, 70000), 1, 3, 1)
           || test_packing_cuda_fp32(RandomMat(1, 1, 70000), 1, 3, 1)
           || test_packing_cuda_fp32(RandomMat(1), 1, 70000, 1)
           || test_packing_cuda_cast_guard()
           || test_packing_cuda_h3_shapes()
#endif // NCNN_CUDA
           ;
}

#if NCNN_VALIDATION
static int test_packing_load_param()
{
    ncnn::ParamDict base;
    if (test_layer_param(ncnn::LayerType::Packing, base, 0) != 0)
        return -1;

    for (int i = 1; i <= 16; i++)
    {
        if (test_layer_param(ncnn::LayerType::Packing, base, 0, i, 0) != 0)
            return -1;
    }

    const int invalid[] = {0, -1, INT_MIN};
    for (int i = 0; i < 3; i++)
    {
        if (test_layer_param(ncnn::LayerType::Packing, base, 0, invalid[i], -1) != 0)
            return -1;
    }

    return 0;
}
#endif // NCNN_VALIDATION

int main()
{
    SRAND(7767517);

    return 0
           || test_packing_0()
           || test_packing_1()
           || test_packing_2()
           || test_packing_3()
           || test_packing_int8()
           || test_packing_boundaries()
#if NCNN_VALIDATION
           || test_packing_load_param()
#endif // NCNN_VALIDATION
           ;
}
