// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "case_pipeline.h"
#include "command.h"
#include "gpu.h"

#include <cstdio>

namespace test_cuda_innerproduct {

using namespace cuda_test;

extern const char layer[] = "InnerProduct";

static int test_cuda_innerproduct(int width, int outputs)
{
    const int size = width * outputs;
    ncnn::ParamDict pd;
    pd.set(0, outputs);
    pd.set(1, 1);
    pd.set(2, size);
    pd.set(8, current_precision() == Precision::int8 ? 1 : 0);

    const auto weights = make_linear_weights(size, outputs, outputs);
    return test_layer(layer, pd, weights, RandomMat(width), "outputs=%d", outputs);
}

static int test_projection(const ncnn::Mat& input, int outputs, bool bias, int activation)
{
    const int width = input.dims == 2 ? input.w : input.w * input.h * input.d * input.c;
    const int size = width * outputs;
    const bool quantized = current_precision() == Precision::int8;
    ncnn::ParamDict pd;
    pd.set(0, outputs);
    pd.set(1, (int)bias);
    pd.set(2, size);
    pd.set(8, (int)quantized);
    pd.set(9, activation);
    if (activation == 2)
    {
        ncnn::Mat params(1);
        params[0] = 0.125f;
        pd.set(10, params);
    }

    auto weights = make_linear_weights(size, outputs, outputs);
    if (quantized)
    {
        for (int i = 0; i < outputs; i++)
            weights[2][i] = i == 0 ? 0.f : 64.f + 8.f * (i % 9);
    }
    if (!bias)
        weights.erase(weights.begin() + 1);

    return test_layer(layer, pd, weights, input, "outputs=%d bias=%d activation=%d", outputs, (int)bias, activation);
}

#if NCNN_INT8
// The common INT8 runner supplies FP32 inputs and prequantized filters.
// Exercise the other model and activation storage combinations directly.
template<Precision storage, bool runtime_weights>
static int check_quantized_input(Precision)
{
    int index;
    if (cudaGetDevice(&index) != cudaSuccess)
        return 1;
    const auto* device = ncnn::get_gpu_device_cuda(index);
    if (!device || !device->is_valid())
        return 1;

    for (const auto& shape : {ncnn::Mat(257), ncnn::Mat(256, 3), ncnn::Mat(5, 3, 16)})
    {
        const int outputs = 17;
        const int width = shape.dims == 2 ? shape.w : shape.w * shape.h * shape.c;
        ncnn::ParamDict pd;
        pd.set(0, outputs);
        pd.set(1, 1);
        pd.set(2, width * outputs);
        pd.set(8, 1);
        auto weights = make_linear_weights(width * outputs, outputs, outputs);
        if (runtime_weights)
            weights[0] = make_input(ncnn::Mat(width * outputs), 0.5f);
        for (int i = 0; i < outputs; i++)
            weights[2][i] = i == 0 ? 0.f : 64.f + 8.f * (i % 9);

        auto opt = fp32_options();
        opt.use_int8_inference = opt.use_int8_storage = true;
        const auto values = make_input(shape, 5.f);
        ncnn::Mat input;
        if (storage == Precision::int8)
            ncnn::quantize_to_int8(values, input, weights[3], opt);
        else
            input = encode(values, storage);
        if (input.empty() || input.elempack != 1)
            return 1;

        Pipeline cpu{std::unique_ptr<ncnn::Layer>(ncnn::create_layer_cpu(layer)), opt};
        if (!cpu.op || cpu.op->load_param(pd))
            return 1;
        cpu.opt.use_bf16_storage = storage == Precision::bf16 && cpu.op->support_bf16_storage;
        const auto reference_input = storage == Precision::int8 || cpu.opt.use_bf16_storage ? input : decode(input, storage);
        std::vector<ncnn::Mat> reference(1);
        if (reference_input.empty() || !cpu.prepare(weights) || cpu.op->forward(reference_input, reference[0], cpu.opt))
            return 1;

        ncnn::CudaCompute cmd(device);
        Pipeline gpu{std::unique_ptr<ncnn::Layer>(ncnn::create_layer_cuda(layer)), opt};
        if (!gpu.op)
            return 1;
        gpu.op->cudadev = device;
        gpu.opt.use_cuda = true;
        gpu.opt.cuda_device_index = index;
        gpu.opt.use_fp16_storage = storage == Precision::fp16;
        gpu.opt.use_bf16_storage = storage == Precision::bf16;
        gpu.opt.use_int8_arithmetic = !runtime_weights;
        if (gpu.op->load_param(pd) || !gpu.op->support_cuda || !gpu.op->support_int8_storage || !gpu.prepare(weights))
            return 1;
        ncnn::CudaTransfer transfer(device);
        if (gpu.op->upload_model(transfer, gpu.opt) || transfer.submit_and_wait())
            return 1;
        gpu.opt.blob_cudaallocator = gpu.opt.workspace_cudaallocator = cmd.blob_allocator();
        ncnn::CudaMat x, y;
        cmd.record_clone(input, x, gpu.opt);
        if (x.empty() || x.elemsize != input.elemsize)
            return 1;
        const int ret = gpu.op->forward(x, y, cmd, gpu.opt);
        if (ret || y.empty() || y.elemsize != 4u || (gpu.opt.use_fp16_storage && !gpu.op->support_fp16_storage)
            || (gpu.opt.use_bf16_storage && !gpu.op->support_bf16_storage))
        {
            std::fprintf(stderr, "InnerProduct %s input, INT8 model, width=%d CUDA return=%d output bytes=%zu\n", precision_name(storage), width, ret, y.elemsize);
            return 1;
        }

        ncnn::Mat actual;
        cmd.record_clone(y, actual, gpu.opt);
        const std::vector<ncnn::Mat> inputs{input};
        const CaseOptions options{Precision::int8};
        const LayerCase c{layer, Precision::int8, pd, weights, inputs, reference, options};
        if (cmd.submit_and_wait() || !matches(actual, reference[0], c))
            return 1;
    }
    return 0;
}
#endif // NCNN_INT8

static int test_cuda_innerproduct_width()
{
    // Keep testing independent shapes when one backend reports a mismatch.
    int result = 0;
    result |= test_cuda_innerproduct(1, 1);
    result |= test_cuda_innerproduct(13, 7);
    result |= test_cuda_innerproduct(128, 32);
    result |= test_cuda_innerproduct(257, 17);
    result |= test_projection(RandomMat(511), 127, false, 0);
    result |= test_projection(RandomMat(512), 128, true, 1);
    result |= test_projection(RandomMat(513), 257, true, 2);
    result |= test_projection(RandomMat(2048), 259, true, 0);
    result |= test_projection(RandomMat(2049), 257, false, 1);
    result |= test_projection(RandomMat(4096), 256, true, 2);
    result |= test_projection(RandomMat(7, 7, 512), 172, true, 0);
    result |= test_projection(RandomMat(512, 8), 65, true, 2);
    result |= test_projection(RandomMat(512, 9), 64, true, 0);
    result |= test_projection(RandomMat(511, 31), 63, false, 0);
    result |= test_projection(RandomMat(512, 32), 64, true, 2);
    result |= test_projection(RandomMat(516, 33), 65, true, 1);
    result |= test_projection(RandomMat(512, 128), 128, false, 0);
    return result;
}

int run()
{
    if (test_cuda_innerproduct_width())
        return 1;
#if NCNN_INT8
    if (current_precision() == Precision::int8)
        return test_check("INT8 input and native INT8 weights", check_quantized_input<Precision::int8, false>)
               || test_check("FP32 input and runtime weight quantization", check_quantized_input<Precision::fp32, true>)
               || test_check("BF16 input and native INT8 weights", check_quantized_input<Precision::bf16, false>)
               || test_check("FP16 input and native INT8 weights", check_quantized_input<Precision::fp16, false>);
#endif // NCNN_INT8
    return 0;
}

} // namespace test_cuda_innerproduct
#endif // NCNN_CUDA
