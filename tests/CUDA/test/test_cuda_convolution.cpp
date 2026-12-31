// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "case_pipeline.h"
#include "command.h"
#include "gpu.h"

namespace test_cuda_convolution {

using namespace cuda_test;

extern const char layer[] = "Convolution";

static int test_cuda_convolution(const ncnn::Mat& a, int outputs, int kernel, int stride, bool requantize = false, int activation = 0)
{
    const int channels = a.c;
    const int size = outputs * channels * kernel * kernel;
    ncnn::ParamDict pd;
    pd.set(0, outputs);
    pd.set(1, kernel);
    pd.set(2, 1);
    pd.set(3, stride);
    pd.set(4, kernel / 2);
    pd.set(5, 1);
    pd.set(6, size);
    pd.set(8, current_precision() == Precision::int8 ? (requantize ? 101 : 1) : 0);
    pd.set(9, activation);

    auto weights = make_linear_weights(size, outputs, outputs);
    if (requantize)
    {
        pd.set(9, 1);
        weights.emplace_back(1);
        weights.back()[0] = 16.f;
    }
    return test_layer(layer, pd, weights, a, "out=%d kernel=%d stride=%d",
                      outputs, kernel, stride);
}

static int test_cuda_pointwise(const ncnn::Mat& a, int outputs, int bias, int activation)
{
    const int size = a.c * outputs;
    ncnn::ParamDict pd;
    pd.set(0, outputs);
    pd.set(1, 1);
    pd.set(5, bias);
    pd.set(6, size);
    pd.set(9, activation);
    auto weights = make_linear_weights(size, outputs, outputs);
    if (!bias)
        weights.pop_back();
    return test_layer(layer, pd, weights, a, "out=%d kernel=1 bias=%d activation=%d", outputs, bias, activation);
}

static int test_cuda_convolution_kernel_stride()
{
    return 0
           || test_cuda_convolution(RandomMat(7, 5, 4), 4, 3, 1)
           || test_cuda_convolution(RandomMat(7, 5, 4), 4, 3, 2)
           || test_cuda_convolution(RandomMat(7, 5, 4), 8, 1, 1);
}

// The shared runner feeds floating activations to quantized models. Also
// exercise already-quantized inputs and exact INT8 output on two streams.
static int check_convolution_int8(Precision precision)
{
    int index;
    if (precision != Precision::int8 || cudaGetDevice(&index) != cudaSuccess)
        return 1;
    const ncnn::CudaDevice* device = ncnn::get_gpu_device_cuda(index);
    Pipeline cpu{std::unique_ptr<ncnn::Layer>(ncnn::create_layer_naive(layer)), fp32_options()};
    Pipeline gpu{std::unique_ptr<ncnn::Layer>(ncnn::create_layer_cuda(layer)), fp32_options()};
    if (!device || !device->is_valid() || !cpu.op || !gpu.op)
        return 1;

    const int channels = 16;
    const int outputs = 32;
    const int size = channels * outputs;
    ncnn::ParamDict pd;
    pd.set(0, outputs);
    pd.set(1, 1);
    pd.set(4, 0);
    pd.set(5, 1);
    pd.set(6, size);
    pd.set(8, 101);
    auto weights = make_linear_weights(size, outputs, outputs);
    weights.emplace_back(1);
    weights.back()[0] = 32.f;
    cpu.opt.use_int8_inference = true;
    gpu.op->cudadev = device;
    gpu.opt.use_cuda = true;
    gpu.opt.cuda_device_index = index;
    gpu.opt.use_int8_inference = gpu.opt.use_int8_storage = gpu.opt.use_int8_arithmetic = true;
    if (cpu.op->load_param(pd) || gpu.op->load_param(pd) || !gpu.op->support_cuda || !gpu.op->support_int8_storage
        || !cpu.prepare(weights) || !gpu.prepare(weights))
        return 1;
    ncnn::CudaTransfer transfer(device);
    if (gpu.op->upload_model(transfer, gpu.opt) || transfer.submit_and_wait())
        return 1;

    ncnn::CudaCompute first(device), second(device);
    ncnn::CudaCompute* commands[] = {&first, &second};
    cudaStream_t streams[2] = {};
    ncnn::Mat inputs[2], expected[2], actual[2];
    ncnn::CudaMat in[2], out[2];
    for (int i = 0; i < 2; i++)
    {
        auto& cmd = *commands[i];
        if (cmd.get_stream(streams[i]) || !streams[i] || !cmd.blob_allocator())
            return 1;
        ncnn::Option opt = gpu.opt;
        opt.blob_cudaallocator = opt.workspace_cudaallocator = cmd.blob_allocator();
        inputs[i].create(33, 17, channels, (size_t)1u);
        if (inputs[i].empty())
            return 1;
        for (int q = 0; q < channels; q++)
        {
            signed char* data = inputs[i].channel(q);
            for (int j = 0; j < 33 * 17; j++)
                data[j] = (signed char)((j * 37 + q * 17 + i * 19) % 255 - 127);
        }
        if (cpu.op->forward(inputs[i], expected[i], cpu.opt) || expected[i].elemsize != 1u)
            return 1;
        cmd.record_clone(inputs[i], in[i], opt);
        if (in[i].empty() || in[i].elemsize != 1u || gpu.op->forward(in[i], out[i], cmd, opt) || out[i].elemsize != 1u)
            return 1;
        cmd.record_clone(out[i], actual[i], opt);
    }
    if (streams[0] == streams[1] || in[0].gpu_data == in[1].gpu_data || out[0].gpu_data == out[1].gpu_data)
        return 1;
    for (int i = 0; i < 2; i++)
    {
        if (commands[i]->submit_and_wait())
            return 1;
        const std::vector<ncnn::Mat> input{inputs[i]}, reference{expected[i]};
        const CaseOptions options{precision};
        const LayerCase c{layer, precision, pd, weights, input, reference, options};
        if (!matches(actual[i], expected[i], c, nullptr, true))
            return 1;
    }
    return 0;
}

int run()
{
    if (test_cuda_convolution_kernel_stride())
        return 1;

    if (current_precision() == Precision::fp32)
    {
        return 0
               || test_cuda_pointwise(RandomMat(33, 31, 64), 65, 1, 1)
               || test_cuda_pointwise(RandomMat(32, 32, 63), 63, 0, 0)
               || test_cuda_pointwise(RandomMat(80, 80, 64), 32, 0, 1)
               || test_cuda_pointwise(RandomMat(40, 40, 128), 128, 1, 4)
               || test_cuda_pointwise(RandomMat(20, 20, 256), 256, 1, 0)
               || test_cuda_pointwise(RandomMat(20, 20, 384), 128, 0, 0)
               || test_cuda_pointwise(RandomMat(16, 16, 256), 512, 1, 0)
               || test_cuda_pointwise(RandomMat(17, 16, 256), 512, 1, 0)
               || test_cuda_convolution(RandomMat(63, 65, 32), 64, 1, 2)
               || test_cuda_pointwise(RandomMat(31, 33, 64), 64, 1, 1)
               || test_cuda_convolution(RandomMat(128, 128, 16), 32, 3, 2)
               || test_cuda_convolution(RandomMat(160, 160, 32), 64, 3, 2, false, 1)
               || test_cuda_convolution(RandomMat(224, 224, 3), 64, 7, 2)
               || test_cuda_convolution(RandomMat(256, 256, 3), 64, 7, 2)
               || test_cuda_convolution(RandomMat(129, 129, 16), 32, 3, 2);
    }

    if (current_precision() == Precision::int8)
    {
        return 0
               || test_cuda_convolution(RandomMat(31, 1, 3), 544, 3, 1)
               || test_cuda_convolution(RandomMat(32, 1, 3), 512, 3, 1)
               || test_cuda_convolution(RandomMat(33, 1, 3), 497, 3, 1, true)
               || test_cuda_convolution(RandomMat(32, 16, 15), 32, 1, 1)
               || test_cuda_convolution(RandomMat(32, 16, 16), 32, 1, 1)
               || test_cuda_convolution(RandomMat(31, 17, 17), 31, 1, 1)
               || test_cuda_convolution(RandomMat(31, 17, 17), 32, 1, 1)
               || test_cuda_convolution(RandomMat(15, 15, 124), 80, 3, 1)
               || test_cuda_convolution(RandomMat(15, 15, 128), 80, 3, 1, true)
               || test_cuda_convolution(RandomMat(55, 57, 32), 32, 3, 1)
               || test_cuda_convolution(RandomMat(28, 28, 64), 64, 3, 2)
               || test_cuda_convolution(RandomMat(224, 224, 3), 64, 7, 2)
               || test_cuda_convolution(RandomMat(56, 56, 64), 64, 3, 1)
               || test_cuda_convolution(RandomMat(28, 28, 128), 128, 3, 1)
               || test_cuda_convolution(RandomMat(14, 14, 256), 256, 3, 1)
               || test_cuda_convolution(RandomMat(7, 7, 512), 512, 3, 1)
               || test_cuda_convolution(RandomMat(56, 56, 64), 128, 3, 2)
               || test_cuda_convolution(RandomMat(56, 56, 64), 256, 1, 1)
               || test_check("native_int8_two_streams", check_convolution_int8);
    }

    return 0;
}

} // namespace test_cuda_convolution
#endif // NCNN_CUDA
