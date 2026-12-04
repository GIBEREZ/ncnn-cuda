// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#if NCNN_CUDA
#include <memory>
#endif

static int test_dropout(const ncnn::Mat& a, float scale, int flag = 0)
{
    ncnn::ParamDict pd;
    pd.set(0, scale);

    std::vector<ncnn::Mat> weights(0);

    int ret = test_layer("Dropout", pd, weights, a, 0.001, flag);
    if (ret != 0)
    {
        fprintf(stderr, "test_dropout failed a.dims=%d a=(%d %d %d %d) scale=%f\n", a.dims, a.w, a.h, a.d, a.c, scale);
    }

    return ret;
}

#if NCNN_CUDA
static ncnn::Mat download_dropout_cuda_mat(const ncnn::CudaMat& src)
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

    if (ncnn::cudaMemcpy(dst.data, src.gpu_data, dst.total() * dst.elemsize, ncnn::cudaMemcpyDeviceToHost) != ncnn::cudaSuccess)
        return ncnn::Mat();
    if (ncnn::cudaDeviceSynchronize() != ncnn::cudaSuccess)
        return ncnn::Mat();

    return dst;
}

static float dropout_cuda_max_error(const ncnn::Mat& expected, const ncnn::Mat& actual)
{
    if (expected.dims != actual.dims || expected.w != actual.w || expected.h != actual.h
            || expected.d != actual.d || expected.c != actual.c)
        return 1e30f;

    float max_error = 0.f;
    const int channel_size = expected.w * expected.h * expected.d;
    for (int q = 0; q < expected.c; q++)
    {
        const float* expected_ptr = expected.channel(q);
        const float* actual_ptr = actual.channel(q);
        for (int i = 0; i < channel_size; i++)
        {
            const float error = fabsf(expected_ptr[i] - actual_ptr[i]);
            if (error > max_error)
                max_error = error;
        }
    }

    return max_error;
}

static int test_dropout_cuda_entry(const ncnn::Mat& a, float scale, bool inplace)
{
    ncnn::ParamDict pd;
    pd.set(0, scale);

    std::unique_ptr<ncnn::Layer> cpu(ncnn::create_layer_cpu("Dropout"));
    std::unique_ptr<ncnn::Layer> cuda(ncnn::create_layer_cuda("Dropout"));
    if (!cpu || !cuda || !cuda->support_cuda)
    {
        fprintf(stderr, "test_dropout_cuda failed to create Dropout layer\n");
        return -1;
    }
    if (cpu->load_param(pd) != 0 || cuda->load_param(pd) != 0)
    {
        fprintf(stderr, "test_dropout_cuda failed to load scale=%f\n", scale);
        return -1;
    }

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_cuda = true;

    ncnn::Mat expected = a.clone();
    if (cpu->forward_inplace(expected, opt) != 0)
    {
        fprintf(stderr, "test_dropout_cuda CPU reference failed\n");
        return -1;
    }

    ncnn::CudaMat input_cuda(a);
    ncnn::CudaMat output_cuda;
    int ret = 0;
    if (inplace)
    {
        output_cuda = input_cuda;
        ret = cuda->forward_inplace(output_cuda, opt);
    }
    else
    {
        ret = cuda->forward(input_cuda, output_cuda, opt);
    }
    if (ret != 0)
    {
        fprintf(stderr, "test_dropout_cuda forward failed inplace=%d scale=%f ret=%d\n", inplace, scale, ret);
        return -1;
    }

    ncnn::Mat actual = download_dropout_cuda_mat(output_cuda);
    if (actual.empty())
    {
        fprintf(stderr, "test_dropout_cuda failed to download output inplace=%d scale=%f\n", inplace, scale);
        return -1;
    }

    const float max_error = dropout_cuda_max_error(expected, actual);
    fprintf(stderr, "test_dropout_cuda inplace=%d dims=%d shape=(%d %d %d %d) scale=%f max_error=%g\n",
            inplace, a.dims, a.w, a.h, a.d, a.c, scale, max_error);
    if (max_error > 0.001f)
        return -1;

    if (!inplace)
    {
        ncnn::Mat input_roundtrip = download_dropout_cuda_mat(input_cuda);
        if (input_roundtrip.empty() || CompareMat(a, input_roundtrip, 0.001f) != 0)
        {
            fprintf(stderr, "test_dropout_cuda ordinary forward modified its input\n");
            return -1;
        }
    }

    return 0;
}

static int test_dropout_cuda_entry(const ncnn::Mat& a, float scale)
{
    return 0
           || test_dropout_cuda_entry(a, scale, false)
           || test_dropout_cuda_entry(a, scale, true);
}

static int test_dropout_cuda_entries()
{
    return 0
           || test_dropout_cuda_entry(RandomMat(127), 1.f)
           || test_dropout_cuda_entry(RandomMat(124), 0.1f)
           || test_dropout_cuda_entry(RandomMat(17, 15), 0.7f)
           || test_dropout_cuda_entry(RandomMat(7, 9, 12), 1.f)
           || test_dropout_cuda_entry(RandomMat(7, 9, 12), 0.3f)
           || test_dropout_cuda_entry(RandomMat(3, 4, 5, 13), 0.2f);
}
#endif

static int test_dropout_0()
{
    return 0
           || test_dropout(RandomMat(5, 6, 7, 24), 1.f)
           || test_dropout(RandomMat(5, 6, 7, 24), 0.2f)
           || test_dropout(RandomMat(7, 8, 9, 12), 0.3f)
           || test_dropout(RandomMat(3, 4, 5, 13), 0.5f)
           || test_dropout(RandomMat(5, 7, 24), 1.f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_dropout(RandomMat(5, 7, 24), 0.2f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_dropout(RandomMat(7, 9, 12), 1.f)
           || test_dropout(RandomMat(7, 9, 12), 0.3f)
           || test_dropout(RandomMat(3, 5, 13), 1.f)
           || test_dropout(RandomMat(3, 5, 13), 0.5f);
}

static int test_dropout_1()
{
    return 0
           || test_dropout(RandomMat(15, 24), 1.f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_dropout(RandomMat(15, 24), 0.6f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_dropout(RandomMat(19, 12), 1.f)
           || test_dropout(RandomMat(19, 12), 0.4f)
           || test_dropout(RandomMat(17, 15), 1.f)
           || test_dropout(RandomMat(17, 15), 0.7f);
}

static int test_dropout_2()
{
    return 0
           || test_dropout(RandomMat(128), 1.f)
           || test_dropout(RandomMat(128), 0.4f)
           || test_dropout(RandomMat(124), 1.f)
           || test_dropout(RandomMat(124), 0.1f)
           || test_dropout(RandomMat(127), 1.f)
           || test_dropout(RandomMat(127), 0.5f);
}

int main()
{
    SRAND(7767517);

    int ret = 0
              || test_dropout_0()
              || test_dropout_1()
              || test_dropout_2();
#if NCNN_CUDA
    if (ret == 0)
        ret = test_dropout_cuda_entries();
#endif

    return ret;
}
