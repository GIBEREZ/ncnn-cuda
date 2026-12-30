// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "layer_case.h"
#include "command.h"
#include "gpu.h"

#include <cstring>
#include <memory>

namespace test_cuda_split {

using namespace cuda_test;

extern const char layer[] = "Split";

static int test_cuda_split(const ncnn::Mat& a, int outputs)
{
    return test_layer(layer, {}, {}, std::vector<ncnn::Mat>{a}, outputs, "outputs=%d", outputs);
}

static int test_cuda_split_outputs()
{
    return 0
           || test_cuda_split(RandomMat(1), 2)
           || test_cuda_split(RandomMat(7, 15), 1)
           || test_cuda_split(RandomMat(7, 3, 5), 3)
           || test_cuda_split(RandomMat(5, 3, 2, 4), 4);
}

static int check_split_aliases(Precision precision)
{
    int index;
    if (cudaGetDevice(&index) != cudaSuccess) return 1;
    const ncnn::CudaDevice* device = ncnn::get_gpu_device_cuda(index);
    std::unique_ptr<ncnn::Layer> cpu(ncnn::create_layer_cpu(layer));
    std::unique_ptr<ncnn::Layer> gpu(ncnn::create_layer_cuda(layer));
    if (!device || !device->is_valid() || !cpu || !gpu || !gpu->support_cuda || !gpu->support_int8_storage)
        return 1;
    gpu->cudadev = device;
    ncnn::CudaCompute cmd(device);
    cudaStream_t stream = nullptr;
    if (cmd.get_stream(stream) || !stream || !cmd.blob_allocator()) return 1;
    ncnn::Option opt = fp32_options();
    opt.use_cuda = true;
    opt.cuda_device_index = index;
    opt.blob_cudaallocator = opt.workspace_cudaallocator = cmd.blob_allocator();
    opt.use_fp16_storage = precision == Precision::fp16;
    opt.use_bf16_storage = precision == Precision::bf16;
    opt.use_int8_storage = opt.use_int8_inference = precision == Precision::int8;

    // Use original bytes. Requantizing -128 would clamp it to -127.
    ncnn::Mat input;
    if (precision == Precision::int8)
    {
        input.create(257, 1, 3, (size_t)1);
        if (input.empty()) return 1;
        for (int q = 0; q < input.c; ++q)
        {
            signed char* values = input.channel(q);
            for (int i = 0; i < input.w; ++i)
                values[i] = (signed char)(((i + 13 * q) & 255) - 128);
        }
    }
    else input = encode(make_input(ncnn::Mat(257, 1, 3)), precision);
    if (input.empty()) return 1;

    std::vector<ncnn::Mat> reference(4), actual(4);
    std::vector<ncnn::CudaMat> inputs(1), outputs(4);
    cmd.record_clone(input, inputs[0], opt);
    if (inputs[0].empty() || cpu->forward({input}, reference, fp32_options()) || gpu->forward(inputs, outputs, cmd, opt))
        return 1;
    const LayerCase comparison{layer, precision, {}, {}, {input}, reference, {precision}};
    for (size_t i = 0; i < outputs.size(); ++i)
    {
        if (reference[i].data != input.data || outputs[i].gpu_data != inputs[0].gpu_data ||
            outputs[i].refcount != inputs[0].refcount || outputs[i].cstep != inputs[0].cstep)
            return 1;
        cmd.record_clone(outputs[i], actual[i], opt);
    }
    if (cmd.submit_and_wait()) return 1;
    for (size_t i = 0; i < actual.size(); ++i)
        if (!matches(actual[i], reference[i], comparison)) return 1;

    // A write through one output must survive the release of the source and writer.
    inputs.clear();
    std::memset(reference[1].data, 0, input.elemsize);
    if (cudaMemsetAsync(outputs[1].gpu_data, 0, input.elemsize, stream) != cudaSuccess) return 1;
    outputs[1].release();
    cmd.record_clone(outputs[3], actual[3], opt);
    return cmd.submit_and_wait() || !matches(actual[3], reference[3], comparison);
}

int run()
{
    return test_cuda_split_outputs()
           || test_check("raw bytes and shared output mutation", check_split_aliases);
}

} // namespace test_cuda_split
#endif // NCNN_CUDA
