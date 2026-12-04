// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#include <string.h>

#if NCNN_CUDA
static ncnn::Mat copy_cuda_result_to_host(const ncnn::CudaMat& blob)
{
    ncnn::Mat host;
    if (blob.dims == 1)
        host.create(blob.w, blob.elemsize);
    else if (blob.dims == 2)
        host.create(blob.w, blob.h, blob.elemsize);
    else if (blob.dims == 3)
        host.create(blob.w, blob.h, blob.c, blob.elemsize);
    else if (blob.dims == 4)
        host.create(blob.w, blob.h, blob.d, blob.c, blob.elemsize);

    if (host.empty())
        return host;

    if (ncnn::cudaMemcpy(host.data, blob.gpu_data, blob.total() * blob.elemsize, ncnn::cudaMemcpyDeviceToHost) != ncnn::cudaSuccess)
    {
        host.release();
        return host;
    }

    return host;
}
#endif // NCNN_CUDA

static int test_deepcopy(const ncnn::Mat& a, int flag = 0)
{
    ncnn::ParamDict pd;

    std::vector<ncnn::Mat> weights(0);

    int ret = test_layer("DeepCopy", pd, weights, a, 0.001, flag);
    if (ret != 0)
    {
        fprintf(stderr, "test_deepcopy failed a.dims=%d a=(%d %d %d %d)\n", a.dims, a.w, a.h, a.d, a.c);
    }

    return ret;
}

#if NCNN_CUDA
static int test_deepcopy_cuda_storage_independence()
{
    ncnn::Layer* op = ncnn::create_layer_cuda(ncnn::layer_to_index("DeepCopy"));
    if (!op)
    {
        fprintf(stderr, "test_deepcopy_cuda_storage_independence failed to create CUDA layer\n");
        return -1;
    }

    if (!op->support_cuda || op->support_inplace)
    {
        fprintf(stderr, "test_deepcopy_cuda_storage_independence unexpected backend flags support_cuda=%d support_inplace=%d\n",
                op->support_cuda, op->support_inplace);
        delete op;
        return -1;
    }

    ncnn::ParamDict pd;
    if (op->load_param(pd) != 0)
    {
        delete op;
        return -1;
    }

    ncnn::Mat input_host = RandomMat(3, 5, 13);
    ncnn::CudaMat input(input_host);
    ncnn::CudaMat output;
    ncnn::Option opt;
    opt.use_cuda = true;

    int ret = op->forward(input, output, opt);
    if (ret != 0)
    {
        delete op;
        fprintf(stderr, "test_deepcopy_cuda_storage_independence forward failed ret=%d\n", ret);
        return -1;
    }

    if (input.cstep != 16 || output.cstep != 16)
    {
        delete op;
        fprintf(stderr, "test_deepcopy_cuda_storage_independence unexpected cstep input=%zu output=%zu\n",
                input.cstep, output.cstep);
        return -1;
    }

    if (input.gpu_data == output.gpu_data)
    {
        delete op;
        fprintf(stderr, "test_deepcopy_cuda_storage_independence output aliases input storage\n");
        return -1;
    }

    ncnn::Mat input_before = copy_cuda_result_to_host(input);
    ncnn::Mat output_before = copy_cuda_result_to_host(output);
    if (input_before.empty() || output_before.empty()
        || CompareMat(input_host, input_before, 0.001f) != 0
        || CompareMat(input_host, output_before, 0.001f) != 0
        || memcmp(input_host.data, output_before.data, input_host.total() * input_host.elemsize) != 0)
    {
        delete op;
        fprintf(stderr, "test_deepcopy_cuda_storage_independence initial output mismatch\n");
        return -1;
    }

    ncnn::Mat mutated_input = input_host.clone();
    mutated_input.fill(0.f);
    if (ncnn::cudaMemcpy(input.gpu_data, mutated_input.data, input.total() * input.elemsize, ncnn::cudaMemcpyHostToDevice) != ncnn::cudaSuccess
        || ncnn::cudaDeviceSynchronize() != ncnn::cudaSuccess)
    {
        delete op;
        fprintf(stderr, "test_deepcopy_cuda_storage_independence failed to mutate input\n");
        return -1;
    }

    ncnn::Mat input_after = copy_cuda_result_to_host(input);
    ncnn::Mat output_unchanged = copy_cuda_result_to_host(output);
    if (input_after.empty() || output_unchanged.empty())
    {
        delete op;
        fprintf(stderr, "test_deepcopy_cuda_storage_independence failed to read back tensors\n");
        return -1;
    }

    for (size_t i = 0; i < input_after.total(); i++)
    {
        if (((const float*)input_after.data)[i] != 0.f)
        {
            delete op;
            fprintf(stderr, "test_deepcopy_cuda_storage_independence input mutation failed at %zu\n", i);
            return -1;
        }
    }

    if (CompareMat(output_before, output_unchanged, 0.001f) != 0
        || memcmp(output_before.data, output_unchanged.data, output_before.total() * output_before.elemsize) != 0)
    {
        delete op;
        fprintf(stderr, "test_deepcopy_cuda_storage_independence output changed after input mutation\n");
        return -1;
    }

    void* output_data = output.gpu_data;
    ret = op->forward(input, output, opt);
    delete op;
    if (ret != 0 || output.gpu_data != output_data || output.gpu_data == input.gpu_data)
    {
        fprintf(stderr, "test_deepcopy_cuda_storage_independence output reuse failed ret=%d\n", ret);
        return -1;
    }

    ncnn::Mat output_reused = copy_cuda_result_to_host(output);
    if (output_reused.empty()
        || CompareMat(mutated_input, output_reused, 0.001f) != 0
        || memcmp(mutated_input.data, output_reused.data, mutated_input.total() * mutated_input.elemsize) != 0)
    {
        fprintf(stderr, "test_deepcopy_cuda_storage_independence reused output mismatch\n");
        return -1;
    }

    return 0;
}
#endif // NCNN_CUDA

static int test_deepcopy_0()
{
    return 0
           || test_deepcopy(RandomMat(5, 6, 7, 24), TEST_LAYER_DISABLE_GPU_TESTING)
           || test_deepcopy(RandomMat(7, 8, 9, 12))
           || test_deepcopy(RandomMat(3, 4, 5, 13))
           || test_deepcopy(RandomMat(5, 7, 24), TEST_LAYER_DISABLE_GPU_TESTING)
           || test_deepcopy(RandomMat(7, 9, 12))
           || test_deepcopy(RandomMat(3, 5, 13));
}

static int test_deepcopy_1()
{
    return 0
           || test_deepcopy(RandomMat(15, 24), TEST_LAYER_DISABLE_GPU_TESTING)
           || test_deepcopy(RandomMat(17, 12))
           || test_deepcopy(RandomMat(19, 15));
}

static int test_deepcopy_2()
{
    return 0
           || test_deepcopy(RandomMat(128))
           || test_deepcopy(RandomMat(124))
           || test_deepcopy(RandomMat(127));
}

int main()
{
    SRAND(7767517);

    return 0
           || test_deepcopy_0()
           || test_deepcopy_1()
           || test_deepcopy_2()
#if NCNN_CUDA
           || test_deepcopy_cuda_storage_independence()
#endif // NCNN_CUDA
        ;
}
