// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#if NCNN_CUDA
#include <memory>
#endif

#if NCNN_VULKAN
#include "command.h"
#include "gpu.h"

#include <math.h>
#endif

static int test_instancenorm(const ncnn::Mat& a, float eps, int affine)
{
    int channels = a.c;

    ncnn::ParamDict pd;
    pd.set(0, affine ? channels : 0);
    pd.set(1, eps);
    pd.set(2, affine);

    std::vector<ncnn::Mat> weights(2);
    weights[0] = RandomMat(channels);
    weights[1] = RandomMat(channels);

    int ret = test_layer("InstanceNorm", pd, weights, a);
    if (ret != 0)
    {
        fprintf(stderr, "test_instancenorm failed a.dims=%d a=(%d %d %d %d) eps=%f affine=%d\n", a.dims, a.w, a.h, a.d, a.c, eps, affine);
    }

    return ret;
}

static int test_instancenorm_0()
{
    return 0
           || test_instancenorm(RandomMat(6, 4, 2), 0.01f, 0)
           || test_instancenorm(RandomMat(3, 3, 12), 0.002f, 0)
           || test_instancenorm(RandomMat(5, 7, 16), 0.02f, 0)
           || test_instancenorm(RandomMat(6, 4, 2), 0.01f, 1)
           || test_instancenorm(RandomMat(3, 3, 12), 0.002f, 1)
           || test_instancenorm(RandomMat(5, 7, 16), 0.02f, 1);
}

static int test_instancenorm_1()
{
    return 0
           || test_instancenorm(RandomMat(5, 4, 3, 3), 0.01f, 0)
           || test_instancenorm(RandomMat(3, 3, 2, 8), 0.002f, 0)
           || test_instancenorm(RandomMat(5, 4, 3, 3), 0.01f, 1)
           || test_instancenorm(RandomMat(3, 3, 2, 8), 0.002f, 1);
}

#if NCNN_CUDA
static int test_instancenorm_cuda(const ncnn::Mat& a, float eps, int affine, bool inplace = true)
{
    const int typeindex = ncnn::layer_to_index("InstanceNorm");
    const int channels = a.c;

    ncnn::ParamDict pd;
    pd.set(0, affine ? channels : 0);
    pd.set(1, eps);
    pd.set(2, affine);

    std::vector<ncnn::Mat> weights;
    if (affine)
    {
        weights.push_back(RandomMat(channels));
        weights.push_back(RandomMat(channels));
    }

    ncnn::Mat expected;
    int ret = test_layer_naive(typeindex, pd, weights, a, expected, 0);
    if (ret != 0)
        return ret;

    std::unique_ptr<ncnn::Layer> op(ncnn::create_layer_cuda(typeindex));
    if (!op || !op->support_cuda || !op->support_inplace)
    {
        fprintf(stderr, "InstanceNorm CUDA inplace implementation is missing\n");
        return -1;
    }

    ncnn::Option opt;
    opt.use_cuda = true;
    ncnn::ModelBinFromMatArray mb(weights.data());
    ncnn::CudaMat input_gpu;
    ncnn::CudaMat output_gpu;
    input_gpu.create_like(a);
    ncnn::CudaMat& actual_gpu = inplace ? input_gpu : output_gpu;
    ncnn::Mat actual = a.clone();
    const size_t bytes = a.total() * a.elemsize;
    if (op->load_param(pd) != 0 || op->load_model(mb) != 0 || !input_gpu.gpu_data || actual.empty()
        || ncnn::cudaMemcpy(input_gpu.gpu_data, a.data, bytes, ncnn::cudaMemcpyHostToDevice) != ncnn::cudaSuccess
        || (inplace ? op->forward_inplace(input_gpu, opt) : op->forward(input_gpu, output_gpu, opt)) != 0
        || ncnn::cudaMemcpy(actual.data, actual_gpu.gpu_data, bytes, ncnn::cudaMemcpyDeviceToHost) != ncnn::cudaSuccess
        || CompareMat(expected, actual) != 0)
    {
        fprintf(stderr, "test_instancenorm_cuda failed a.dims=%d a=(%d %d %d %d) eps=%g affine=%d inplace=%d\n",
                a.dims, a.w, a.h, a.d, a.c, eps, affine, inplace);
        return -1;
    }

    return 0;
}

static int test_instancenorm_cuda_shapes()
{
    return 0
           || test_instancenorm_cuda(RandomMat(1), 1e-5f, 0)
           || test_instancenorm_cuda(RandomMat(1, 1, 1), 1e-5f, 1)
           || test_instancenorm_cuda(RandomMat(43, 3), 0.002f, 0)
           || test_instancenorm_cuda(RandomMat(43, 3, 5), 0.002f, 1)
           || test_instancenorm_cuda(RandomMat(5, 7, 9, 3), 0.01f, 0)
           || test_instancenorm_cuda(RandomMat(5, 7, 9, 3), 0.01f, 1, false)
           || test_instancenorm_cuda(RandomMat(64, 64, 128), 1e-5f, 1)
           || test_instancenorm_cuda(RandomMat(32, 32, 256), 1e-5f, 1)
           || test_instancenorm_cuda(RandomMat(16, 16, 512), 1e-5f, 1)
           || test_instancenorm_cuda(RandomMat(8, 8, 512), 1e-5f, 1)
           || test_instancenorm_cuda(RandomMat(224, 224, 64), 1e-5f, 1)
           || test_instancenorm_cuda(RandomMat(224, 224, 3), 1e-5f, 1)
           || test_instancenorm_cuda(RandomMat(4096, 1, 1), 1e-5f, 1)
           || test_instancenorm_cuda(RandomMat(512, 1, 1), 1e-5f, 1);
}
#endif // NCNN_CUDA

#if NCNN_VULKAN
static ncnn::Mat instancenorm_reference(const ncnn::Mat& a, float eps)
{
    const int size = a.w * a.h * a.d;
    ncnn::Mat expected = a.clone();
    for (int q = 0; q < a.c; q++)
    {
        const float* ptr = a.channel(q);
        float* outptr = expected.channel(q);
        double sum = 0.0;
        for (int i = 0; i < size; i++)
            sum += ptr[i];
        const double mean = sum / size;
        double sqsum = 0.0;
        for (int i = 0; i < size; i++)
        {
            const double d = ptr[i] - mean;
            sqsum += d * d;
        }
        const double inv_stddev = 1.0 / sqrt(sqsum / size + eps);
        for (int i = 0; i < size; i++)
            outptr[i] = (float)((ptr[i] - mean) * inv_stddev);
    }

    return expected;
}

static int test_instancenorm_gpu_reference(const ncnn::Mat& a, float tolerance = 0.005f)
{
    const float eps = 1e-5f;
    ncnn::Mat expected = instancenorm_reference(a, eps);

    ncnn::ParamDict pd;
    pd.set(0, 0);
    pd.set(1, eps);
    pd.set(2, 0);

    ncnn::Option opt;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;

    for (int subgroup = 0; subgroup < 2; subgroup++)
    {
        opt.use_subgroup_ops = subgroup != 0;
        ncnn::Mat b;
        int ret = test_layer_gpu(ncnn::layer_to_index("InstanceNorm"), pd, std::vector<ncnn::Mat>(), opt, a, b, ncnn::Mat(), 0);
        // allow rounding in the existing float coeffs/norm shaders, including FMA
        if (ret != 233 && (ret != 0 || CompareMat(expected, b, tolerance) != 0))
        {
            fprintf(stderr, "test_instancenorm_gpu_reference failed a=(%d %d %d %d) subgroup=%d\n", a.w, a.h, a.d, a.c, subgroup);
            return -1;
        }
    }

    return 0;
}

static int test_instancenorm_gpu_numerics()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    const int channels[] = {1, 4};
    for (int c = 0; c < 2; c++)
    {
        ncnn::Mat a(256, 256, channels[c]);
        for (int q = 0; q < a.c; q++)
        {
            float* ptr = a.channel(q);
            for (int i = 0; i < a.w * a.h; i++)
                ptr[i] = 10.1f + q * 0.5f;
        }
        if (test_instancenorm_gpu_reference(a) != 0)
            return -1;

        a.create(257, 255, channels[c]);
        for (int q = 0; q < a.c; q++)
        {
            float* ptr = a.channel(q);
            for (int i = 0; i < a.w * a.h; i++)
                ptr[i] = 10.f + q * 0.5f + (i % 7 - 3) * 0.125f;
        }
        if (test_instancenorm_gpu_reference(a) != 0)
            return -1;

        // keep small squared deviations from being lost after large outliers
        a.create(1024, 2048, channels[c]);
        for (int q = 0; q < a.c; q++)
        {
            float* ptr = a.channel(q);
            for (int i = 0; i < a.w * a.h; i++)
                ptr[i] = ((i / 4) % 2 ? -1.f : 1.f) / 64;
            for (int i = 0; i < 4; i++)
                ptr[i] = 64.f;
            for (int i = 4; i < 8; i++)
                ptr[i] = -64.f;
        }
        if (test_instancenorm_gpu_reference(a, 0.0001f) != 0)
            return -1;
    }

    return 0;
}

static int test_instancenorm_gpu_dispatch()
{
    if (ncnn::get_gpu_count() == 0)
        return 0;

    ncnn::Mat a(2, 1, 65537);
    for (int q = 0; q < a.c; q++)
    {
        float* ptr = a.channel(q);
        ptr[0] = -1.f;
        ptr[1] = 1.f;
    }
    const float eps = 1e-5f;
    ncnn::Mat expected = instancenorm_reference(a, eps);

    ncnn::ParamDict pd;
    pd.set(0, 0);
    pd.set(1, eps);
    pd.set(2, 0);

    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device();
    for (int subgroup = 0; subgroup < 2; subgroup++)
    {
        ncnn::Option opt;
        opt.use_vulkan_compute = true;
        opt.use_subgroup_ops = subgroup != 0;
        opt.use_fp16_packed = false;
        opt.use_fp16_storage = false;
        opt.use_fp16_arithmetic = false;
        opt.use_bf16_packed = false;
        opt.use_bf16_storage = false;

        ncnn::VkAllocator* blob_vkallocator = vkdev->acquire_blob_allocator();
        ncnn::VkAllocator* staging_vkallocator = vkdev->acquire_staging_allocator();
        opt.blob_vkallocator = blob_vkallocator;
        opt.workspace_vkallocator = blob_vkallocator;
        opt.staging_vkallocator = staging_vkallocator;

        ncnn::Layer* op = ncnn::create_layer_vulkan("InstanceNorm");
        op->vkdev = vkdev;
        op->load_param(pd);
        ncnn::ModelBinFromMatArray mb(0);
        op->load_model(mb);
        int ret = op->create_pipeline(opt);

        ncnn::Mat b;
        if (ret == 0)
        {
            // clone directly to avoid the packing shader's separate channel dispatch limit
            ncnn::VkCompute cmd(vkdev);
            ncnn::VkMat a_gpu;
            cmd.record_clone(a, a_gpu, opt);
            ret = op->forward_inplace(a_gpu, cmd, opt);
            if (ret == 0)
            {
                cmd.record_clone(a_gpu, b, opt);
                ret = cmd.submit_and_wait();
            }
        }

        op->destroy_pipeline(opt);
        delete op;
        vkdev->reclaim_blob_allocator(blob_vkallocator);
        vkdev->reclaim_staging_allocator(staging_vkallocator);

        if (ret != 0 || CompareMat(expected, b, 0.001f) != 0)
        {
            fprintf(stderr, "test_instancenorm_gpu_dispatch failed a=(%d %d %d %d) subgroup=%d ret=%d\n", a.w, a.h, a.d, a.c, subgroup, ret);
            return -1;
        }
    }
    return 0;
}
#endif // NCNN_VULKAN

int main()
{
    SRAND(7767517);

    return 0
           || test_instancenorm_0()
           || test_instancenorm_1()
#if NCNN_CUDA
           || test_instancenorm_cuda_shapes()
#endif // NCNN_CUDA
#if NCNN_VULKAN
           || test_instancenorm_gpu_numerics()
           || test_instancenorm_gpu_dispatch()
#endif // NCNN_VULKAN
           ;
}
