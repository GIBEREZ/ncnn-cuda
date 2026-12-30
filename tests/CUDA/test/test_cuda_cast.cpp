// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "command.h"
#include "gpu.h"
#include <memory>

namespace test_cuda_cast {

using namespace cuda_test;

extern const char layer[] = "Cast";

static int test_cuda_cast(const ncnn::Mat& a)
{
    const auto p = current_precision();
    const int from = p == Precision::fp32 ? 1 : p == Precision::fp16 ? 2 : p == Precision::bf16 ? 4 : 3;
    const int to = from == 1 ? 2 : 1;
    ncnn::ParamDict pd;
    pd.set(0, from);
    pd.set(1, to);
    if (test_layer(layer, pd, {}, a, "type_from=%d type_to=%d", from, to))
        return 1;
    if (p != Precision::fp32)
        return 0;

    pd.set(1, 4);
    return test_layer(layer, pd, {}, a, "type_from=1 type_to=4");
}

static int test_cast_boundaries()
{
    ncnn::Mat values(15);
    const float samples[] = {-65504.f, -128.f, -127.f, -1.5f, -0.5f, -0.00006103515625f, -0.f, 0.f,
                             0.00006103515625f, 0.5f, 1.5f, 126.5f, 127.f, 128.f, 65504.f};
    for (int i = 0; i < values.w; ++i)
        values[i] = samples[i];
    if (test_cuda_cast(values))
        return 1;
    const Precision p = current_precision();
    const int type = p == Precision::fp32 ? 1 : p == Precision::fp16 ? 2 : p == Precision::bf16 ? 4 : 3;
    ncnn::ParamDict pd;
    pd.set(0, type);
    pd.set(1, type);
    return test_layer(layer, pd, {}, values, "type_from=%d type_to=%d", type, type);
}

// Exercise signed byte -128 directly. The normal INT8 input encoder saturates
// at -127, so it cannot produce the full set of Cast input values.
static int test_cast_int8_range(Precision precision)
{
    if (precision != Precision::int8)
        return 1;

    int device_index;
    if (cudaGetDevice(&device_index) != cudaSuccess)
        return 1;
    const ncnn::CudaDevice* device = ncnn::get_gpu_device_cuda(device_index);
    std::unique_ptr<ncnn::Layer> cpu(ncnn::create_layer_cpu(layer));
    std::unique_ptr<ncnn::Layer> cuda(ncnn::create_layer_cuda(layer));
    if (!device || !device->is_valid() || !cpu || !cuda)
        return 1;

    ncnn::ParamDict pd;
    pd.set(0, 3);
    pd.set(1, 1);
    cuda->cudadev = device;
    if (cpu->load_param(pd) || cuda->load_param(pd) || !cuda->support_cuda || !cuda->support_int8_storage)
        return 1;

    ncnn::Mat values(256, (size_t)1u);
    if (values.empty())
        return 1;
    signed char* bytes = values;
    for (int i = 0; i < values.w; ++i)
        bytes[i] = (signed char)(i - 128);

    ncnn::Mat reference, actual;
    if (cpu->forward(values, reference, fp32_options()) || reference.empty() || reference.w != values.w || reference.elemsize != 4u)
        return 1;
    ncnn::CudaCompute cmd(device);
    ncnn::Option opt = fp32_options();
    opt.use_cuda = true;
    opt.cuda_device_index = device_index;
    opt.use_int8_storage = true;
    opt.blob_cudaallocator = opt.workspace_cudaallocator = cmd.blob_allocator();
    ncnn::CudaMat input, output;
    if (!opt.blob_cudaallocator)
        return 1;
    cmd.record_clone(values, input, opt);
    if (input.empty() || input.elemsize != 1u || cuda->forward(input, output, cmd, opt) || output.empty() || output.elemsize != 4u)
        return 1;
    cmd.record_clone(output, actual, opt);
    if (cmd.submit_and_wait() || actual.empty() || actual.dims != 1 || actual.w != values.w || actual.elemsize != 4u)
        return 1;
    for (int i = 0; i < values.w; ++i)
        if (actual[i] != reference[i] || actual[i] != (float)bytes[i])
            return 1;
    return 0;
}

static int test_cuda_cast_storage()
{
    return 0
           || test_cuda_cast(make_input(ncnn::Mat(17), 32.f))
           || test_cuda_cast(make_input(ncnn::Mat(7, 3, 5), 64.f))
           || test_cast_boundaries()
           || test_cuda_cast(make_input(ncnn::Mat(1), 32.f))
           || test_cuda_cast(make_input(ncnn::Mat(7, 11), 64.f))
           || test_cuda_cast(make_input(ncnn::Mat(1, 1, 1031), 64.f))
           || test_cuda_cast(make_input(ncnn::Mat(63, 1, 17), 64.f))
           || test_cuda_cast(make_input(ncnn::Mat(64, 1, 17), 64.f))
           || test_cuda_cast(make_input(ncnn::Mat(65, 1, 17), 64.f))
           || test_cuda_cast(make_input(ncnn::Mat(32, 16, 9), 64.f))
           || test_cuda_cast(make_input(ncnn::Mat(7, 11, 9, 5), 64.f))
           || (current_precision() == Precision::int8 && test_check("INT8 range [-128,127]", test_cast_int8_range));
}

int run()
{
    return test_cuda_cast_storage();
}

} // namespace test_cuda_cast
#endif // NCNN_CUDA
