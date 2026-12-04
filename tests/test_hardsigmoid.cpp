// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

static int test_hardsigmoid(const ncnn::Mat& a, float alpha, float beta, int flag = 0)
{
    ncnn::ParamDict pd;
    pd.set(0, alpha);
    pd.set(1, beta);

    std::vector<ncnn::Mat> weights(0);

    int ret = test_layer("HardSigmoid", pd, weights, a, 0.001, flag);
    if (ret != 0)
    {
        fprintf(stderr, "test_hardsigmoid failed a.dims=%d a=(%d %d %d %d) alpha=%f beta=%f\n", a.dims, a.w, a.h, a.d, a.c, alpha, beta);
    }

    return ret;
}

#if NCNN_CUDA
static int test_hardsigmoid_cuda_forward(const ncnn::Mat& a, float alpha, float beta)
{
    ncnn::ParamDict pd;
    pd.set(0, alpha);
    pd.set(1, beta);

    ncnn::Layer* cpu = ncnn::create_layer_cpu("HardSigmoid");
    if (!cpu || cpu->load_param(pd) != 0)
    {
        delete cpu;
        return -1;
    }

    ncnn::Option cpu_opt;
    cpu_opt.num_threads = 1;
    cpu_opt.use_packing_layout = false;
    cpu_opt.use_fp16_packed = false;
    cpu_opt.use_fp16_storage = false;
    cpu_opt.use_fp16_arithmetic = false;
    cpu_opt.use_bf16_packed = false;
    cpu_opt.use_bf16_storage = false;

    ncnn::Mat expected = a.clone();
    int ret = cpu->forward_inplace(expected, cpu_opt);
    delete cpu;
    if (ret != 0)
        return -1;

    ncnn::Layer* cuda = ncnn::create_layer_cuda("HardSigmoid");
    if (!cuda || cuda->load_param(pd) != 0)
    {
        delete cuda;
        return -1;
    }

    ncnn::Option cuda_opt;
    cuda_opt.use_cuda = true;
    ncnn::CudaMat input_gpu(a);
    ncnn::CudaMat output_gpu;
    ret = cuda->forward(input_gpu, output_gpu, cuda_opt);
    delete cuda;
    if (ret != 0)
        return -1;

    ncnn::Mat actual;
    if (output_gpu.dims == 1)
        actual.create(output_gpu.w, output_gpu.elemsize);
    else if (output_gpu.dims == 2)
        actual.create(output_gpu.w, output_gpu.h, output_gpu.elemsize);
    else if (output_gpu.dims == 3)
        actual.create(output_gpu.w, output_gpu.h, output_gpu.c, output_gpu.elemsize);
    else if (output_gpu.dims == 4)
        actual.create(output_gpu.w, output_gpu.h, output_gpu.d, output_gpu.c, output_gpu.elemsize);
    else
        return -1;

    if (ncnn::cudaMemcpy(actual.data, output_gpu.gpu_data, actual.total() * actual.elemsize, ncnn::cudaMemcpyDeviceToHost) != ncnn::cudaSuccess)
        return -1;

    return CompareMat(expected, actual, 0.001f);
}

static ncnn::Mat HardsigmoidBoundaryMat(float alpha, float beta)
{
    const float lower = -beta / alpha;
    const float upper = (1.f / alpha) + lower;

    ncnn::Mat a(8);
    float* ptr = a;
    ptr[0] = lower - 1.f;
    ptr[1] = lower;
    ptr[2] = lower + 0.125f;
    ptr[3] = 0.f;
    ptr[4] = upper - 0.125f;
    ptr[5] = upper;
    ptr[6] = upper + 1.f;
    ptr[7] = -0.f;
    return a;
}

static int test_hardsigmoid_cuda_boundaries(float alpha, float beta)
{
    const ncnn::Mat a = HardsigmoidBoundaryMat(alpha, beta);
    int ret = test_hardsigmoid(a, alpha, beta);
    if (ret != 0)
        return ret;
    return test_hardsigmoid_cuda_forward(a, alpha, beta);
}
#endif // NCNN_CUDA

// cpu pack8/pack16 cases reuse the Vulkan pack4 path covered by the pack4 cases
// keep the 1d sizes for dispatch boundary coverage
static int test_hardsigmoid_0()
{
    return 0
           || test_hardsigmoid(RandomMat(5, 6, 7, 24), 0.5f, 0.5f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_hardsigmoid(RandomMat(7, 8, 9, 12), 0.5f, 0.5f)
           || test_hardsigmoid(RandomMat(3, 4, 5, 13), 0.5f, 0.5f)
           || test_hardsigmoid(RandomMat(3, 3, 48), 0.5f, 0.5f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_hardsigmoid(RandomMat(5, 7, 24), 0.5f, 0.5f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_hardsigmoid(RandomMat(7, 9, 12), 0.5f, 0.5f)
           || test_hardsigmoid(RandomMat(3, 5, 13), 0.5f, 0.5f);
}

static int test_hardsigmoid_1()
{
    return 0
           || test_hardsigmoid(RandomMat(19, 48), 0.5f, 0.5f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_hardsigmoid(RandomMat(15, 24), 0.5f, 0.5f, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_hardsigmoid(RandomMat(17, 12), 0.5f, 0.5f)
           || test_hardsigmoid(RandomMat(19, 15), 0.5f, 0.5f);
}

static int test_hardsigmoid_2()
{
    int ret = 0
              || test_hardsigmoid(RandomMat(128), 0.5f, 0.5f)
              || test_hardsigmoid(RandomMat(124), 0.5f, 0.5f)
              || test_hardsigmoid(RandomMat(127), 0.5f, 0.5f)
              || test_hardsigmoid(RandomMat(3, 4, 5, 7), 0.2f, 0.5f)
              || test_hardsigmoid(RandomMat(5, 7, 13), 1.f / 6.f, 0.5f);
#if NCNN_CUDA
    ret = ret
          || test_hardsigmoid_cuda_boundaries(0.2f, 0.5f)
          || test_hardsigmoid_cuda_boundaries(1.f / 6.f, 0.5f);
#endif // NCNN_CUDA
    return ret;
}

int main()
{
    SRAND(7767517);

    return 0
           || test_hardsigmoid_0()
           || test_hardsigmoid_1()
           || test_hardsigmoid_2();
}
