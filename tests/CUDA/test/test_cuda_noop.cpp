// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "layer_case.h"
#include "command.h"
#include "gpu.h"

#include <cstring>
#include <memory>

namespace test_cuda_noop {

using namespace cuda_test;

extern const char layer[] = "Noop";

static int test_cuda_noop(const ncnn::Mat& a)
{
    return test_layer(layer, {}, {}, a);
}

static int test_cuda_noop_shapes()
{
    return 0
           || test_cuda_noop(RandomMat(1))
           || test_cuda_noop(RandomMat(129))
           || test_cuda_noop(RandomMat(15, 24))
           || test_cuda_noop(RandomMat(7, 5, 3))
           || test_cuda_noop(RandomMat(3, 4, 5, 7))
           || test_layer(layer, {}, {}, std::vector<ncnn::Mat>{RandomMat(7, 3, 5), RandomMat(257)}, 2, "outputs=2");
}

static int check_noop_aliases(Precision precision)
{
    int index;
    if (cudaGetDevice(&index) != cudaSuccess) return 1;
    const ncnn::CudaDevice* device = ncnn::get_gpu_device_cuda(index);
    std::unique_ptr<ncnn::Layer> cpu(ncnn::create_layer_cpu(layer));
    std::unique_ptr<ncnn::Layer> gpu(ncnn::create_layer_cuda(layer));
    if (!device || !device->is_valid() || !cpu || !gpu || !gpu->support_cuda || !gpu->support_inplace || !gpu->support_int8_storage)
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

    std::vector<ncnn::Mat> reference(2), actual(2);
    std::vector<ncnn::CudaMat> inputs(2), outputs(2);
    for (int j = 0; j < 2; ++j)
    {
        const int width = 257 + j;
        if (precision == Precision::int8)
        {
            // Bypass quantization so the minimum signed byte reaches the layer.
            reference[j].create(width, (size_t)1);
            if (reference[j].empty()) return 1;
            signed char* values = reference[j];
            for (int i = 0; i < width; ++i)
                values[i] = (signed char)(((i + j * 11) & 255) - 128);
        }
        else reference[j] = encode(make_input(ncnn::Mat(width), 1.f, 0.f, j * 11), precision);
        if (reference[j].empty()) return 1;
        cmd.record_clone(reference[j], inputs[j], opt);
        if (inputs[j].empty()) return 1;
    }
    std::vector<ncnn::Mat> ordinary(2);
    if (cpu->forward(reference, ordinary, fp32_options()) || cpu->forward_inplace(reference, fp32_options()) ||
        gpu->forward(inputs, outputs, cmd, opt))
        return 1;
    const LayerCase comparison{layer, precision, {}, {}, reference, reference, {precision}};
    for (int j = 0; j < 2; ++j)
    {
        if (outputs[j].gpu_data != inputs[j].gpu_data || outputs[j].refcount != inputs[j].refcount ||
            outputs[j].cstep != inputs[j].cstep || outputs[j].gpu_data == inputs[1 - j].gpu_data)
            return 1;
        cmd.record_clone(outputs[j], actual[j], opt);
    }
    if (cmd.submit_and_wait()) return 1;
    for (int j = 0; j < 2; ++j)
        if (!matches(actual[j], ordinary[j], comparison) || !matches(actual[j], reference[j], comparison)) return 1;

    // The CUDA graph treats Noop as a sharing layer, including prefix outputs.
    std::vector<ncnn::CudaMat> prefix(1);
    if (gpu->forward(inputs, prefix, cmd, opt) || prefix.size() != 1 || prefix[0].gpu_data != inputs[0].gpu_data)
        return 1;

    // In-place execution must leave both aliases intact. Mutate only the first pair.
    if (gpu->forward_inplace(outputs, cmd, opt)) return 1;
    std::memset(reference[0].data, 0, reference[0].elemsize);
    if (cudaMemsetAsync(outputs[0].gpu_data, 0, outputs[0].elemsize, stream) != cudaSuccess) return 1;
    for (int j = 0; j < 2; ++j)
    {
        if (outputs[j].gpu_data != inputs[j].gpu_data || outputs[j].refcount != inputs[j].refcount) return 1;
        cmd.record_clone(inputs[j], actual[j], opt);
    }
    outputs.clear();
    if (cmd.submit_and_wait()) return 1;
    for (int j = 0; j < 2; ++j)
        if (!matches(actual[j], reference[j], comparison)) return 1;
    return 0;
}

int run()
{
    return test_cuda_noop_shapes()
           || test_check("raw bytes and paired alias mutation", check_noop_aliases);
}

} // namespace test_cuda_noop
#endif // NCNN_CUDA
