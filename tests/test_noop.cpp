// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#include <memory>

static int test_noop(const ncnn::Mat& a, int flag = 0)
{
    ncnn::ParamDict pd;

    std::vector<ncnn::Mat> weights(0);

    std::vector<ncnn::Mat> as(1);
    as[0] = a;

    int ret = test_layer("Noop", pd, weights, as, 1, 0.001, flag);
    if (ret != 0)
    {
        fprintf(stderr, "test_noop failed a.dims=%d a=(%d %d %d %d)\n", a.dims, a.w, a.h, a.d, a.c);
    }

    return ret;
}

static int test_noop_4d()
{
    return 0
           || test_noop(RandomMat(1, 1, 1, 1))
           || test_noop(RandomMat(5, 7, 3, 24), TEST_LAYER_DISABLE_GPU_TESTING)
           || test_noop(RandomMat(7, 9, 5, 12))
           || test_noop(RandomMat(3, 5, 4, 13));
}

static int test_noop_0()
{
    return 0
           || test_noop(RandomMat(1, 1, 1))
           || test_noop(RandomMat(5, 7, 24), TEST_LAYER_DISABLE_GPU_TESTING)
           || test_noop(RandomMat(7, 9, 12))
           || test_noop(RandomMat(3, 5, 13));
}

static int test_noop_1()
{
    return 0
           || test_noop(RandomMat(1, 1))
           || test_noop(RandomMat(15, 24), TEST_LAYER_DISABLE_GPU_TESTING)
           || test_noop(RandomMat(17, 12))
           || test_noop(RandomMat(19, 15));
}

static int test_noop_2()
{
    return 0
           || test_noop(RandomMat(1))
           || test_noop(RandomMat(128))
           || test_noop(RandomMat(124))
           || test_noop(RandomMat(127));
}

static int test_noop_h3()
{
    return 0
           || test_noop(RandomMat(5120, 1))
           || test_noop(RandomMat(5120, 64));
}

static int test_noop_multi_blob()
{
    ncnn::ParamDict pd;
    std::vector<ncnn::Mat> weights(0);

    std::vector<ncnn::Mat> as(4);
    as[0] = RandomMat(31);
    as[1] = RandomMat(7, 11);
    as[2] = RandomMat(5, 7, 3);
    as[3] = RandomMat(3, 5, 2, 7);

    return test_layer("Noop", pd, weights, as, 4, 0.001, 0);
}

#if NCNN_CUDA
static int download_cuda_mat(const ncnn::CudaMat& src, ncnn::Mat& dst)
{
    const int dims = src.dims;
    if (dims == 1)
        dst.create(src.w, src.elemsize);
    else if (dims == 2)
        dst.create(src.w, src.h, src.elemsize);
    else if (dims == 3)
        dst.create(src.w, src.h, src.c, src.elemsize);
    else if (dims == 4)
        dst.create(src.w, src.h, src.d, src.c, src.elemsize);
    else
        return -1;

    if (dst.empty())
        return -1;

    return ncnn::cudaMemcpy(dst.data, src.gpu_data, dst.total() * dst.elemsize, ncnn::cudaMemcpyDeviceToHost) == ncnn::cudaSuccess ? 0 : -1;
}

static int test_noop_cuda_counts(int bottom_count, int top_count)
{
    std::vector<ncnn::Mat> inputs(bottom_count);
    for (int i = 0; i < bottom_count; i++)
    {
        if (i % 4 == 0)
            inputs[i] = RandomMat(3 + i);
        else if (i % 4 == 1)
            inputs[i] = RandomMat(3 + i, 5 + i);
        else if (i % 4 == 2)
            inputs[i] = RandomMat(3 + i, 5 + i, 2 + i);
        else
            inputs[i] = RandomMat(3 + i, 5 + i, 2 + i, 2 + i);
    }

    ncnn::Option opt;
    opt.lightmode = true;
    opt.use_cuda = true;

    ncnn::ParamDict pd;

    std::unique_ptr<ncnn::Layer> cpu_op(ncnn::create_layer_cpu("Noop"));
    if (!cpu_op || cpu_op->load_param(pd) != 0)
        return -1;

    std::vector<ncnn::Mat> cpu_outputs = inputs;
    if (cpu_op->forward_inplace(cpu_outputs, opt) != 0)
        return -1;

    std::unique_ptr<ncnn::Layer> cuda_op(ncnn::create_layer_cuda("Noop"));
    if (!cuda_op || cuda_op->load_param(pd) != 0)
        return -1;

    std::vector<ncnn::CudaMat> bottom_blobs(bottom_count);
    for (int i = 0; i < bottom_count; i++)
        bottom_blobs[i] = ncnn::CudaMat(inputs[i]);

    std::vector<ncnn::CudaMat> top_blobs(top_count);
    if (cuda_op->forward(bottom_blobs, top_blobs, opt) != 0 || (int)top_blobs.size() != top_count)
        return -1;

    std::vector<void*> top_ptrs(top_count);
    for (int i = 0; i < top_count; i++)
    {
        if (top_blobs[i].gpu_data != bottom_blobs[i].gpu_data)
            return -1;
        top_ptrs[i] = top_blobs[i].gpu_data;
    }

    bottom_blobs.clear();
    for (int i = 0; i < top_count; i++)
    {
        if (top_blobs[i].gpu_data != top_ptrs[i])
            return -1;

        ncnn::Mat output;
        if (download_cuda_mat(top_blobs[i], output) != 0 || CompareMat(output, cpu_outputs[i]) != 0)
            return -1;
    }

    std::vector<ncnn::CudaMat> inplace_blobs(bottom_count);
    for (int i = 0; i < bottom_count; i++)
        inplace_blobs[i] = ncnn::CudaMat(inputs[i]);

    std::vector<void*> inplace_ptrs(bottom_count);
    for (int i = 0; i < bottom_count; i++)
        inplace_ptrs[i] = inplace_blobs[i].gpu_data;

    if (cuda_op->forward_inplace(inplace_blobs, opt) != 0)
        return -1;

    for (int i = 0; i < bottom_count; i++)
    {
        if (inplace_blobs[i].gpu_data != inplace_ptrs[i])
            return -1;

        ncnn::Mat output;
        if (download_cuda_mat(inplace_blobs[i], output) != 0 || CompareMat(output, inputs[i]) != 0)
            return -1;
    }

    return 0;
}

static int test_noop_cuda_generic_counts()
{
    return 0
           || test_noop_cuda_counts(1, 1)
           || test_noop_cuda_counts(2, 1)
           || test_noop_cuda_counts(4, 2)
           || test_noop_cuda_counts(6, 1);
}
#endif // NCNN_CUDA

int main()
{
    SRAND(7767517);

    return 0
           || test_noop_4d()
           || test_noop_0()
           || test_noop_1()
           || test_noop_2()
           || test_noop_h3()
           || test_noop_multi_blob()
#if NCNN_CUDA
           || test_noop_cuda_generic_counts()
#endif // NCNN_CUDA
        ;
}
