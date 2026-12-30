// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "command.h"
#include "datareader.h"
#include "gpu.h"
#include <cstring>
#include <memory>

namespace test_cuda_embed {

using namespace cuda_test;

extern const char layer[] = "Embed";

static int test_cuda_embed(int words, int width, int vocabulary, int bias)
{
    const bool int8 = current_precision() == Precision::int8;
    ncnn::ParamDict pd;
    pd.set(0, width);
    pd.set(1, vocabulary);
    pd.set(2, bias);
    pd.set(3, width * vocabulary);
    pd.set(18, int8 ? 1 : 0);

    ncnn::Mat indices(words);
    int* ids = indices;
    for (int i = 0; i < words; ++i)
        ids[i] = (i * 7) % (vocabulary + 2) - 1;

    const auto table = make_input(ncnn::Mat(width * vocabulary), int8 ? 64.f : 1.f);
    std::vector<ncnn::Mat> weights = {int8 ? encode(table, Precision::int8) : table};
    if (bias) weights.push_back(RandomMat(width));
    if (int8)
    {
        ncnn::Mat scale(1);
        scale[0] = 64.f;
        weights.push_back(scale);
    }
    return test_layer(layer, pd, weights, indices, "width=%d vocabulary=%d bias=%d", width, vocabulary, bias);
}

static int test_cuda_embed_bounds()
{
    const bool int8 = current_precision() == Precision::int8;
    ncnn::ParamDict pd;
    pd.set(0, 8);
    pd.set(1, 3);
    pd.set(2, 1);
    pd.set(3, 24);
    pd.set(18, int8 ? 2 : 0);

    ncnn::Mat table = make_input(ncnn::Mat(24), int8 ? 110.f : 1.015625f);
    std::vector<ncnn::Mat> weights = {int8 ? encode(table, Precision::int8) : table, RandomMat(8)};
    if (int8)
    {
        ncnn::Mat scale(1);
        scale[0] = 47.25f;
        weights.push_back(scale);
    }
    return test_layer(layer, pd, weights, IntArray(-99999, 1, 3, 100000), "width=8 vocabulary=3 bias=1 clamped indices");
}

#if NCNN_WEIGHT_QUANT
static int test_cuda_embed_q8_0(int width, int bias)
{
    const int size = width * 5;
    ncnn::ParamDict pd;
    pd.set(0, width);
    pd.set(1, 5);
    pd.set(2, bias);
    pd.set(3, size);
    pd.set(18, 900);

    ncnn::Mat table(size, (size_t)1u);
    ncnn::Mat descales(size / 32 * 2, (size_t)1u);
    for (int i = 0; i < size; i++)
        ((signed char*)table.data)[i] = (signed char)((i * 53) % 256 - 128);
    for (int i = 0; i < size / 32; i++)
    {
        const unsigned short bits = ncnn::float32_to_float16((i % 7 - 3) * 0.03125f);
        ((unsigned char*)descales.data)[2 * i] = (unsigned char)bits;
        ((unsigned char*)descales.data)[2 * i + 1] = (unsigned char)(bits >> 8);
    }
    std::vector<ncnn::Mat> weights = {table};
    if (bias) weights.push_back(RandomMat(width));
    weights.push_back(descales);
    return test_layer(layer, pd, weights, IntArray(-1, 2, 5, 2), "Q8_0 width=%d vocabulary=5 bias=%d FP16 block multipliers", width, bias);
}

// Exercise the untagged table and 4-byte-aligned descale record from a model.
// Compare every FP32 output bit, including the result of adding the FP32 bias.
static int check_embed_q8_0_model(Precision)
{
    int index = 0;
    if (cudaGetDevice(&index) != cudaSuccess)
        return 1;
    const ncnn::CudaDevice* device = ncnn::get_gpu_device_cuda(index);
    std::unique_ptr<ncnn::Layer> cpu(ncnn::create_layer_naive(layer));
    std::unique_ptr<ncnn::Layer> gpu(ncnn::create_layer_cuda(layer));
    if (!device || !cpu || !gpu || !gpu->support_cuda)
        return 1;

    gpu->cudadev = device;
    ncnn::ParamDict pd;
    pd.set(0, 33);
    pd.set(1, 3);
    pd.set(2, 1);
    pd.set(3, 99);
    pd.set(18, 900);
    if (gpu->load_param(pd) == 0)
        return 1;
    pd.set(0, 32);
    pd.set(3, 96);

    alignas(16) unsigned char bytes[96 + 32 * sizeof(float) + 8] = {};
    for (int i = 0; i < 96; i++)
        bytes[i] = (unsigned char)(i * 59);
    for (int i = 0; i < 32; i++)
    {
        const float bias = (i - 13) * 0.0012345f;
        std::memcpy(bytes + 96 + i * sizeof(float), &bias, sizeof(float));
    }
    for (int i = 0; i < 3; i++)
    {
        const unsigned short bits = ncnn::float32_to_float16((i - 1) * 0.0923f);
        bytes[224 + i * 2] = (unsigned char)bits;
        bytes[225 + i * 2] = (unsigned char)(bits >> 8);
    }
    for (ncnn::Layer* op : {cpu.get(), gpu.get()})
    {
        const unsigned char* ptr = bytes;
        ncnn::DataReaderFromMemory reader(ptr, sizeof(bytes));
        if (op->load_param(pd) || op->load_model(ncnn::ModelBinFromDataReader(reader)) || ptr != bytes + sizeof(bytes))
            return 1;
    }

    ncnn::Option opt = fp32_options();
    opt.use_cuda = true;
    opt.cuda_device_index = index;
    opt.use_int8_inference = opt.use_int8_storage = true;
    ncnn::CudaTransfer transfer(device);
    if (!gpu->support_int8_storage || gpu->upload_model(transfer, opt) || transfer.submit_and_wait())
        return 1;
    const ncnn::Mat ids = IntArray(2, 1, -1, 42);
    ncnn::Mat expected, actual;
    if (cpu->forward(ids, expected, fp32_options()))
        return 1;
    ncnn::CudaCompute cmd(device);
    opt.blob_cudaallocator = opt.workspace_cudaallocator = cmd.blob_allocator();
    ncnn::CudaMat input, output;
    cmd.record_clone(ids, input, opt);
    if (input.empty() || gpu->forward(input, output, cmd, opt))
        return 1;
    cmd.record_clone(output, actual, opt);
    return cmd.submit_and_wait() || actual.empty() || actual.elemsize != sizeof(float)
           || actual.dims != 2 || actual.w != 32 || actual.h != 4
           || std::memcmp(actual.data, expected.data, 128 * sizeof(float)) != 0;
}
#endif

static int test_cuda_embed_indices()
{
    return 0
           || test_cuda_embed(1, 3, 5, 0)
           || test_cuda_embed(19, 7, 11, 1)
           || test_cuda_embed(32, 16, 17, 0)
           || test_cuda_embed(3, 28, 8, 1)
           || test_cuda_embed(3, 32, 8, 1)
           || test_cuda_embed(3, 33, 8, 1)
           || test_cuda_embed(257, 128, 1024, 1)
           || test_cuda_embed(17, 129, 71, 0)
           || test_cuda_embed_bounds();
}

// Pass the original FP32 bias directly to load_model. Rounding it to either
// 16-bit format would lose the residual after cancellation.
static int check_embed_bias_precision(Precision precision)
{
    int index;
    if (cudaGetDevice(&index) != cudaSuccess)
        return 1;
    const ncnn::CudaDevice* device = ncnn::get_gpu_device_cuda(index);
    std::unique_ptr<ncnn::Layer> gpu(ncnn::create_layer_cuda(layer));
    if (!device || !gpu || !gpu->support_cuda)
        return 1;
    gpu->cudadev = device;

    ncnn::ParamDict pd;
    pd.set(0, 1);
    pd.set(1, 1);
    pd.set(2, 1);
    pd.set(3, 1);
    ncnn::Mat table(1), bias(1);
    table[0] = 1.f + 1.f / 4096;
    bias[0] = -1.f + 1.f / 4096;
    const ncnn::Mat weights[] = {table, bias};
    if (gpu->load_param(pd) || gpu->load_model(ncnn::ModelBinFromMatArray(weights)))
        return 1;

    ncnn::Option opt = fp32_options();
    opt.use_cuda = true;
    opt.cuda_device_index = index;
    opt.use_fp16_storage = precision == Precision::fp16;
    opt.use_bf16_storage = precision == Precision::bf16;
    ncnn::CudaTransfer transfer(device);
    if (gpu->upload_model(transfer, opt) || transfer.submit_and_wait())
        return 1;

    ncnn::CudaCompute cmd(device);
    opt.blob_cudaallocator = opt.workspace_cudaallocator = cmd.blob_allocator();
    ncnn::CudaMat input, output;
    cmd.record_clone(IntArray(0), input, opt);
    if (input.empty() || gpu->forward(input, output, cmd, opt))
        return 1;
    ncnn::Mat actual, expected(1);
    expected[0] = 1.f / 4096;
    const ncnn::Mat encoded = encode(expected, precision);
    cmd.record_clone(output, actual, opt);
    return cmd.submit_and_wait() || actual.empty() || actual.elemsize != encoded.elemsize
           || std::memcmp(actual.data, encoded.data, encoded.elemsize) != 0;
}

int run()
{
    if (test_cuda_embed_indices())
        return 1;
    if (current_precision() == Precision::fp16 || current_precision() == Precision::bf16)
        return test_check("narrow table and FP32 bias", check_embed_bias_precision);
#if NCNN_WEIGHT_QUANT
    if (current_precision() == Precision::int8)
        return test_cuda_embed_q8_0(32, 0) || test_cuda_embed_q8_0(96, 1)
               || test_check("Q8_0 raw model exact FP32", check_embed_q8_0_model);
#endif
    return 0;
}

} // namespace test_cuda_embed
#endif // NCNN_CUDA
