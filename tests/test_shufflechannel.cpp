// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#include "layer_type.h"

#include <limits.h>

#if NCNN_CUDA
#include <memory>
#endif

static int test_shufflechannel(const ncnn::Mat& a, int group, int reverse)
{
    ncnn::ParamDict pd;
    pd.set(0, group);
    pd.set(1, reverse);

    std::vector<ncnn::Mat> weights(0);

    int ret = test_layer("ShuffleChannel", pd, weights, a);
    if (ret != 0)
    {
        fprintf(stderr, "test_shufflechannel failed a.dims=%d a=(%d %d %d %d) group=%d reverse=%d\n", a.dims, a.w, a.h, a.d, a.c, group, reverse);
    }

    return ret;
}

static int test_shufflechannel(int w, int h, int c, int group, int reverse)
{
    return test_shufflechannel(RandomMat(w, h, c), group, reverse);
}

static int test_shufflechannel(int w, int h, int d, int c, int group, int reverse)
{
    return test_shufflechannel(RandomMat(w, h, d, c), group, reverse);
}

static ncnn::Mat ShuffleChannelPatternMat(int w, int h, int d, int c)
{
    ncnn::Mat m(w, h, d, c);

    for (int q = 0; q < c; q++)
    {
        float* ptr = m.channel(q);
        for (int i = 0; i < w * h * d; i++)
        {
            ptr[i] = q * 1000.f + i;
        }
    }

    return m;
}

#if NCNN_CUDA
static int test_shufflechannel_cuda_fp32(const ncnn::Mat& a, int group, int reverse)
{
    ncnn::ParamDict pd;
    pd.set(0, group);
    pd.set(1, reverse);
    const int type = ncnn::LayerType::ShuffleChannel;
    std::vector<ncnn::Mat> weights;
    ncnn::Mat reference, actual;
    if (test_layer_naive(type, pd, weights, a, reference, 0)
        || test_layer_cuda(type, pd, weights, ncnn::Option(), a, actual, ncnn::Mat(), 0)
        || CompareMat(reference, actual, 0.f))
    {
        fprintf(stderr, "FP32 CUDA shuffle failed (%d %d %d %d) group=%d reverse=%d\n", a.w, a.h, a.d, a.c, group, reverse);
        return -1;
    }
    return 0;
}

static int test_shufflechannel_cuda_pool()
{
    int device = -1;
    if (ncnn::cudaGetDevice(&device) != ncnn::cudaSuccess)
        return -1;
    ncnn::CudaAllocator* pool = ncnn::CudaAllocator::get_device_pool(device);
    if (!pool)
    {
#if CUDART_VERSION >= 11020
        int supported = 0;
        if (ncnn::cudaDeviceGetAttribute(&supported, ncnn::cudaDevAttrMemoryPoolsSupported, device) != ncnn::cudaSuccess)
            return -1;
        if (supported != 0)
        {
            fprintf(stderr, "ShuffleChannel failed to obtain a supported CUDA blob pool on device %d\n", device);
            return -1;
        }
#endif
        fprintf(stderr, "ShuffleChannel CUDA blob pool unavailable on device %d\n", device);
        return 0;
    }

    const ncnn::Mat a = RandomMat(20, 20, 232);
    ncnn::ParamDict pd;
    pd.set(0, 2);
    pd.set(1, 1);
    ncnn::Mat reference;
    if (test_layer_naive(ncnn::LayerType::ShuffleChannel, pd, std::vector<ncnn::Mat>(), a, reference, 0))
        return -1;

    std::unique_ptr<ncnn::Layer> op(ncnn::create_layer_cuda(ncnn::LayerType::ShuffleChannel));
    if (!op || !op->support_cuda || op->load_param(pd))
        return -1;

    ncnn::Option opt;
    opt.use_cuda = true;
    opt.blob_cudaallocator = pool;
    ncnn::CudaMat input(a), output;
    output.create_like(input);
    if (input.empty() || output.empty() || op->forward(input, output, opt) || output.allocator != pool)
        return -1;

    const void* pooled_data = output.gpu_data;
    if (op->forward(input, output, opt) || output.gpu_data != pooled_data)
        return -1;

    ncnn::Mat actual;
    actual.create_like(output);
    if (actual.empty() || ncnn::cudaMemcpy(actual.data, output.gpu_data, actual.total() * actual.elemsize, ncnn::cudaMemcpyDeviceToHost) != ncnn::cudaSuccess)
        return -1;
    return CompareMat(reference, actual, 0.f);
}

static int test_shufflechannel_cuda_cases()
{
    return 0
           || test_shufflechannel_cuda_fp32(RandomMat(28, 28, 116), 2, 0)
           || test_shufflechannel_cuda_fp32(RandomMat(14, 14, 232), 2, 0)
           || test_shufflechannel_cuda_fp32(RandomMat(7, 7, 464), 2, 0)
           || test_shufflechannel_cuda_fp32(RandomMat(56, 56, 96), 3, 0)
           || test_shufflechannel_cuda_fp32(RandomMat(80, 80, 64), 4, 0)
           || test_shufflechannel_cuda_fp32(RandomMat(28, 28, 116), 2, 1)
           || test_shufflechannel_cuda_fp32(RandomMat(5, 3, 2, 18), 3, 1)
           || test_shufflechannel_cuda_fp32(RandomMat(40, 40, 116), 2, 0)
           || test_shufflechannel_cuda_fp32(RandomMat(20, 20, 232), 2, 0)
           || test_shufflechannel_cuda_fp32(RandomMat(10, 10, 464), 2, 0)
           || test_shufflechannel_cuda_fp32(RandomMat(1, 1, 4), 2, 1)
           || test_shufflechannel_cuda_fp32(RandomMat(1, 1, 1), 1, 0);
}

static int test_shufflechannel_cuda_roundtrip(const ncnn::Mat& a, int group)
{
    std::vector<ncnn::Mat> weights(0);

    ncnn::ParamDict pd;
    pd.set(0, group);
    pd.set(1, 0);

    ncnn::Mat shuffled;
    int ret = test_layer_cuda(ncnn::LayerType::ShuffleChannel, pd, weights, ncnn::Option(), a, shuffled, ncnn::Mat(), 0);
    if (ret != 0)
        return -1;

    pd.set(1, 1);

    ncnn::Mat restored;
    ret = test_layer_cuda(ncnn::LayerType::ShuffleChannel, pd, weights, ncnn::Option(), shuffled, restored, ncnn::Mat(), 0);
    if (ret != 0)
        return -1;

    if (CompareMat(a, restored) != 0)
    {
        fprintf(stderr, "test_shufflechannel cuda roundtrip failed a=(%d %d %d %d) group=%d\n",
                a.w, a.h, a.d, a.c, group);
        return -1;
    }

    return 0;
}
#endif // NCNN_CUDA

static int test_shufflechannel_3()
{
    const ncnn::Mat a3 = ShuffleChannelPatternMat(2, 3, 1, 6);
    const ncnn::Mat a4 = ShuffleChannelPatternMat(5, 3, 2, 18);

    int ret = 0
              || test_shufflechannel(a3, 3, 0)
              || test_shufflechannel(a3, 3, 1)
              || test_shufflechannel(a4, 3, 0)
              || test_shufflechannel(a4, 3, 1);

#if NCNN_CUDA
    if (ret == 0)
        ret = test_shufflechannel_cuda_roundtrip(a3, 3);
    if (ret == 0)
        ret = test_shufflechannel_cuda_roundtrip(a4, 3);
#endif // NCNN_CUDA

    return ret;
}

static int test_shufflechannel_0()
{
    return 0
           || test_shufflechannel(3, 7, 1, 1, 0)
           || test_shufflechannel(5, 7, 2, 2, 0)
           || test_shufflechannel(3, 9, 3, 3, 0)
           || test_shufflechannel(5, 7, 4, 2, 0)
           || test_shufflechannel(3, 7, 12, 3, 0)
           || test_shufflechannel(5, 9, 12, 4, 0)
           || test_shufflechannel(3, 7, 12, 6, 0)
           || test_shufflechannel(5, 7, 15, 3, 0)
           || test_shufflechannel(3, 9, 15, 5, 0)
           || test_shufflechannel(5, 7, 16, 2, 0)
           || test_shufflechannel(5, 9, 16, 4, 0)
           || test_shufflechannel(3, 7, 16, 8, 0)
           || test_shufflechannel(1, 1, 20, 2, 0)
           || test_shufflechannel(5, 7, 20, 2, 0)
           || test_shufflechannel(5, 7, 24, 2, 0)
           || test_shufflechannel(3, 7, 24, 3, 0)
           || test_shufflechannel(5, 9, 24, 4, 0)
           || test_shufflechannel(3, 7, 32, 2, 0)
           || test_shufflechannel(3, 7, 32, 8, 0)
           || test_shufflechannel(5, 7, 48, 2, 0)
           || test_shufflechannel(5, 7, 48, 3, 0)
           || test_shufflechannel(5, 9, 64, 4, 0);
}

static int test_shufflechannel_1()
{
    return 0
           || test_shufflechannel(3, 7, 1, 1, 1)
           || test_shufflechannel(5, 7, 2, 2, 1)
           || test_shufflechannel(3, 9, 3, 3, 1)
           || test_shufflechannel(5, 7, 4, 2, 1)
           || test_shufflechannel(3, 7, 12, 3, 1)
           || test_shufflechannel(5, 9, 12, 4, 1)
           || test_shufflechannel(3, 7, 12, 6, 1)
           || test_shufflechannel(5, 7, 15, 3, 1)
           || test_shufflechannel(3, 9, 15, 5, 1)
           || test_shufflechannel(5, 7, 16, 2, 1)
           || test_shufflechannel(5, 9, 16, 4, 1)
           || test_shufflechannel(3, 7, 16, 8, 1)
           || test_shufflechannel(1, 1, 20, 10, 1)
           || test_shufflechannel(5, 7, 20, 2, 1)
           || test_shufflechannel(5, 7, 24, 2, 1)
           || test_shufflechannel(3, 7, 24, 3, 1)
           || test_shufflechannel(5, 9, 24, 4, 1)
           || test_shufflechannel(3, 7, 32, 2, 1)
           || test_shufflechannel(3, 7, 32, 8, 1)
           || test_shufflechannel(5, 7, 48, 2, 1)
           || test_shufflechannel(5, 7, 48, 3, 1)
           || test_shufflechannel(3, 7, 64, 4, 1);
}

static int test_shufflechannel_2()
{
    return 0
           || test_shufflechannel(5, 3, 2, 24, 2, 0)
           || test_shufflechannel(3, 5, 3, 15, 3, 0)
           || test_shufflechannel(5, 3, 2, 16, 8, 0)
           || test_shufflechannel(5, 3, 2, 24, 2, 1)
           || test_shufflechannel(3, 5, 3, 15, 5, 1)
           || test_shufflechannel(5, 3, 2, 16, 8, 1);
}

#if NCNN_VALIDATION
static int test_shufflechannel_load_param()
{
    ncnn::ParamDict base;
    base.set(0, 2);
    if (test_layer_param(ncnn::LayerType::ShuffleChannel, base, 0) != 0)
        return -1;

    const int invalid[] = {0, -1, -8, INT_MIN};
    for (int i = 0; i < 4; i++)
    {
        if (test_layer_param(ncnn::LayerType::ShuffleChannel, base, 0, invalid[i], -1) != 0)
            return -1;
    }

    return 0;
}
#endif // NCNN_VALIDATION

int main()
{
    SRAND(7767517);

    return 0
#if NCNN_CUDA
           || test_shufflechannel_cuda_cases()
           || test_shufflechannel_cuda_pool()
#endif // NCNN_CUDA
           || test_shufflechannel_3()
           || test_shufflechannel_2()
           || test_shufflechannel_0()
           || test_shufflechannel_1()
#if NCNN_VALIDATION
           || test_shufflechannel_load_param()
#endif // NCNN_VALIDATION
           ;
}
