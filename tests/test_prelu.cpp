// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#if NCNN_CUDA
#include <memory>
#endif

static int test_prelu(const ncnn::Mat& a, int num_slope, int flag = 0)
{
    ncnn::ParamDict pd;
    pd.set(0, num_slope);

    std::vector<ncnn::Mat> weights(1);
    weights[0] = RandomMat(num_slope);

    int ret = test_layer("PReLU", pd, weights, a, 0.001, flag);
    if (ret != 0)
    {
        fprintf(stderr, "test_prelu failed a.dims=%d a=(%d %d %d %d) num_slope=%d\n", a.dims, a.w, a.h, a.d, a.c, num_slope);
    }

    return ret;
}

#if NCNN_CUDA
static ncnn::Mat download_prelu_cuda_mat(const ncnn::CudaMat& src)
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
        const size_t channel_size = (size_t)src.w * src.h * src.d;
        for (int q = 0; q < src.c; q++)
        {
            unsigned char* dst_ptr = (unsigned char*)dst.data + q * dst.cstep * dst.elemsize;
            const unsigned char* src_ptr = (const unsigned char*)src.gpu_data + q * src.cstep * src.elemsize;
            if (ncnn::cudaMemcpy(dst_ptr, src_ptr, channel_size * src.elemsize, ncnn::cudaMemcpyDeviceToHost) != ncnn::cudaSuccess)
                return ncnn::Mat();
        }
    }

    if (ncnn::cudaDeviceSynchronize() != ncnn::cudaSuccess)
        return ncnn::Mat();

    return dst;
}

static void create_prelu_cuda_output_view(ncnn::CudaMat& output, const ncnn::CudaMat& input, int cstep_extra)
{
    if (input.dims <= 2)
    {
        if (input.dims == 1)
            output.create(input.w, input.elemsize);
        else
            output.create(input.w, input.h, input.elemsize);
        return;
    }

    ncnn::CudaMat storage;
    const size_t output_cstep = input.cstep + cstep_extra;
    storage.create((int)(output_cstep * input.c), input.elemsize);
    output = storage;
    output.dims = input.dims;
    output.w = input.w;
    output.h = input.h;
    output.d = input.d;
    output.c = input.c;
    output.cstep = output_cstep;
}

static int test_prelu_cuda_direct(const ncnn::Mat& a, int num_slope, bool preallocate_output, int output_cstep_extra = 0)
{
    ncnn::ParamDict pd;
    pd.set(0, num_slope);

    std::vector<ncnn::Mat> weights(1);
    weights[0] = RandomMat(num_slope);

    std::unique_ptr<ncnn::Layer> cpu(ncnn::create_layer_naive("PReLU"));
    if (!cpu)
    {
        fprintf(stderr, "test_prelu_cuda_direct failed to create cpu layer\n");
        return -1;
    }

    ncnn::ModelBinFromMatArray cpu_model(weights.data());
    if (cpu->load_param(pd) != 0 || cpu->load_model(cpu_model) != 0)
    {
        fprintf(stderr, "test_prelu_cuda_direct failed to load cpu model\n");
        return -1;
    }

    ncnn::Mat reference;
    ncnn::Option cpu_opt;
    cpu_opt.num_threads = 1;
    int ret = cpu->forward(a, reference, cpu_opt);
    if (ret != 0)
    {
        fprintf(stderr, "test_prelu_cuda_direct cpu reference failed a.dims=%d num_slope=%d\n", a.dims, num_slope);
        return ret;
    }

    std::unique_ptr<ncnn::Layer> cuda(ncnn::create_layer_cuda("PReLU"));
    if (!cuda || !cuda->support_cuda)
    {
        fprintf(stderr, "test_prelu_cuda_direct failed to create cuda layer\n");
        return -1;
    }

    ncnn::ModelBinFromMatArray cuda_model(weights.data());
    if (cuda->load_param(pd) != 0 || cuda->load_model(cuda_model) != 0)
    {
        fprintf(stderr, "test_prelu_cuda_direct failed to load cuda model\n");
        return -1;
    }

    ncnn::Option opt;
    opt.use_cuda = true;
    opt.use_packing_layout = false;

    ncnn::CudaMat input(a);
    if (input.empty())
    {
        fprintf(stderr, "test_prelu_cuda_direct failed to upload input\n");
        return -1;
    }

    ncnn::CudaMat output;
    if (preallocate_output)
        create_prelu_cuda_output_view(output, input, output_cstep_extra);

    ret = cuda->forward(input, output, opt);
    if (ret != 0)
    {
        fprintf(stderr, "test_prelu_cuda_direct cuda forward failed ret=%d a.dims=%d a=(%d %d %d %d) num_slope=%d preallocated=%d\n",
                ret, a.dims, a.w, a.h, a.d, a.c, num_slope, preallocate_output);
        return ret;
    }

    ncnn::Mat actual = download_prelu_cuda_mat(output);
    ncnn::Mat input_after = download_prelu_cuda_mat(input);
    if (actual.empty() || input_after.empty())
    {
        fprintf(stderr, "test_prelu_cuda_direct failed to download cuda output\n");
        return -1;
    }

    ret = CompareMat(reference, actual, 0.001f);
    if (ret != 0)
    {
        fprintf(stderr, "test_prelu_cuda_direct output mismatch a.dims=%d a=(%d %d %d %d) num_slope=%d preallocated=%d\n",
                a.dims, a.w, a.h, a.d, a.c, num_slope, preallocate_output);
        return ret;
    }

    ret = CompareMat(a, input_after, 0.f);
    if (ret != 0)
    {
        fprintf(stderr, "test_prelu_cuda_direct input was modified a.dims=%d a=(%d %d %d %d) num_slope=%d preallocated=%d\n",
                a.dims, a.w, a.h, a.d, a.c, num_slope, preallocate_output);
        return ret;
    }

    return 0;
}

static int test_prelu_cuda_output_shape_check()
{
    const ncnn::Mat a = RandomMat(7, 9, 12);
    const int num_slope = 12;

    ncnn::ParamDict pd;
    pd.set(0, num_slope);
    std::vector<ncnn::Mat> weights(1);
    weights[0] = RandomMat(num_slope);

    std::unique_ptr<ncnn::Layer> cuda(ncnn::create_layer_cuda("PReLU"));
    if (!cuda || !cuda->support_cuda)
        return -1;

    ncnn::ModelBinFromMatArray cuda_model(weights.data());
    if (cuda->load_param(pd) != 0 || cuda->load_model(cuda_model) != 0)
        return -1;

    ncnn::Option opt;
    opt.use_cuda = true;
    opt.use_packing_layout = false;

    ncnn::CudaMat input(a);
    ncnn::CudaMat wrong_output(a.w + 1, a.h, a.c, a.elemsize);
    if (input.empty() || wrong_output.empty())
        return -1;

    if (cuda->forward(input, wrong_output, opt) == 0)
    {
        fprintf(stderr, "test_prelu_cuda_output_shape_check accepted mismatched output shape\n");
        return -1;
    }

    ncnn::CudaMat layout_storage;
    layout_storage.create((int)((input.cstep - 2) * input.c), input.elemsize);
    ncnn::CudaMat bad_layout = layout_storage;
    bad_layout.dims = input.dims;
    bad_layout.w = input.w;
    bad_layout.h = input.h;
    bad_layout.d = input.d;
    bad_layout.c = input.c;
    bad_layout.cstep = input.cstep - 2;

    if (bad_layout.empty() || cuda->forward(input, bad_layout, opt) == 0)
    {
        fprintf(stderr, "test_prelu_cuda_output_shape_check accepted undersized output cstep\n");
        return -1;
    }

    ncnn::Mat input_after = download_prelu_cuda_mat(input);
    if (input_after.empty() || CompareMat(a, input_after, 0.f) != 0)
    {
        fprintf(stderr, "test_prelu_cuda_output_shape_check modified input on rejected output\n");
        return -1;
    }

    return 0;
}

static int test_prelu_cuda_non_inplace()
{
    return 0
           || test_prelu_cuda_direct(RandomMat(127), 127, false)
           || test_prelu_cuda_direct(RandomMat(19, 15), 1, true)
           || test_prelu_cuda_direct(RandomMat(7, 9, 12), 12, true, 1)
           || test_prelu_cuda_direct(RandomMat(7, 9, 12), 1, false)
           || test_prelu_cuda_direct(RandomMat(3, 5, 3, 13), 13, false)
           || test_prelu_cuda_direct(RandomMat(3, 5, 3, 13), 1, true)
           || test_prelu_cuda_output_shape_check();
}
#endif // NCNN_CUDA

// cpu pack8/pack16 cases reuse the Vulkan pack4 path covered by the pack4 cases
// keep the 1d sizes for dispatch boundary coverage
static int test_prelu_0()
{
    return 0
           || test_prelu(RandomMat(5, 7, 24), 24, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_prelu(RandomMat(5, 7, 24), 1, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_prelu(RandomMat(5, 7, 32), 32, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_prelu(RandomMat(5, 7, 32), 1, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_prelu(RandomMat(7, 9, 12), 12)
           || test_prelu(RandomMat(7, 9, 12), 1)
           || test_prelu(RandomMat(3, 5, 13), 13)
           || test_prelu(RandomMat(3, 5, 13), 1);
}

static int test_prelu_1()
{
    return 0
           || test_prelu(RandomMat(15, 24), 24, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_prelu(RandomMat(15, 24), 1, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_prelu(RandomMat(15, 32), 32, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_prelu(RandomMat(15, 32), 1, TEST_LAYER_DISABLE_GPU_TESTING)
           || test_prelu(RandomMat(17, 12), 12)
           || test_prelu(RandomMat(17, 12), 1)
           || test_prelu(RandomMat(19, 15), 15)
           || test_prelu(RandomMat(19, 15), 1);
}

static int test_prelu_2()
{
    return 0
           || test_prelu(RandomMat(128), 128)
           || test_prelu(RandomMat(128), 1)
           || test_prelu(RandomMat(124), 124)
           || test_prelu(RandomMat(124), 1)
           || test_prelu(RandomMat(120), 120)
           || test_prelu(RandomMat(120), 1)
           || test_prelu(RandomMat(127), 127)
           || test_prelu(RandomMat(127), 1);
}

static int test_prelu_3()
{
    return 0
           || test_prelu(RandomMat(5, 3, 2, 24), 24)
           || test_prelu(RandomMat(5, 3, 2, 24), 1)
           || test_prelu(RandomMat(3, 5, 3, 13), 13)
           || test_prelu(RandomMat(3, 5, 3, 13), 1);
}

int main()
{
    SRAND(7767517);

    return 0
           || test_prelu_3()
           || test_prelu_0()
           || test_prelu_1()
           || test_prelu_2()
#if NCNN_CUDA
           || test_prelu_cuda_non_inplace()
#endif // NCNN_CUDA
           ;
}
