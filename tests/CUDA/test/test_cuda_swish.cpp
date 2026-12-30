// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "case_pipeline.h"
#include "command.h"
#include "gpu.h"

#include <cstdio>

namespace test_cuda_swish {

using namespace cuda_test;

extern const char layer[] = "Swish";

static int test_cuda_swish(const ncnn::Mat& a)
{
    return test_layer(layer, {}, {}, a);
}

static int test_cuda_swish_shapes()
{
    return 0
           || test_cuda_swish(RandomMat(1))
           || test_cuda_swish(RandomMat(129))
           || test_cuda_swish(RandomMat(15, 24))
           || test_cuda_swish(RandomMat(7, 5, 3))
           || test_cuda_swish(RandomMat(3, 4, 5, 7));
}

static int test_cuda_swish_parity()
{
    return 0
           || test_cuda_swish(RandomMat(124))
           || test_cuda_swish(RandomMat(127))
           || test_cuda_swish(RandomMat(128))
           || test_cuda_swish(RandomMat(17, 12))
           || test_cuda_swish(RandomMat(19, 15))
           || test_cuda_swish(RandomMat(3, 5, 13))
           || test_cuda_swish(RandomMat(5, 7, 24))
           || test_cuda_swish(RandomMat(7, 9, 12))
           || test_cuda_swish(RandomMat(3, 4, 5, 13))
           || test_cuda_swish(RandomMat(5, 6, 7, 24))
           || test_cuda_swish(RandomMat(7, 8, 9, 12))
           || test_cuda_swish(RandomMat(257))
           || test_cuda_swish(RandomMat(100000))
           || test_cuda_swish(RandomMat(56, 56, 64))
           || test_cuda_swish(RandomMat(28, 28, 128))
           || test_cuda_swish(make_input(ncnn::Mat(257), 32.f));
}

// The standard FP16 suite requests storage only. Exercise the separate
// FP32 gate and FP16 multiplication with the same CPU comparison tolerances.
static int check_fp16_arithmetic(Precision precision)
{
    int index;
    if (cudaGetDevice(&index) != cudaSuccess) return 1;
    const ncnn::CudaDevice* device = ncnn::get_gpu_device_cuda(index);
    if (!device || !device->is_valid() || !device->info.support_fp16_arithmetic()) return 1;

    ncnn::CudaCompute cmd(device);
    cudaStream_t stream = nullptr;
    if (cmd.get_stream(stream) || !stream || stream == cudaStreamLegacy || stream == cudaStreamPerThread || !cmd.blob_allocator())
        return 1;

    Pipeline cpu{std::unique_ptr<ncnn::Layer>(ncnn::create_layer_naive(layer)), fp32_options()};
    Pipeline gpu{std::unique_ptr<ncnn::Layer>(ncnn::create_layer_cuda(layer)), fp32_options()};
    if (!cpu.op || !gpu.op || !gpu.op->support_cuda || !gpu.op->support_inplace) return 1;
    gpu.op->cudadev = device;
    gpu.opt.use_cuda = true;
    gpu.opt.cuda_device_index = index;
    gpu.opt.blob_cudaallocator = gpu.opt.workspace_cudaallocator = cmd.blob_allocator();
    gpu.opt.use_fp16_storage = precision == Precision::fp16;
    gpu.opt.use_bf16_storage = precision == Precision::bf16;
    gpu.opt.use_fp16_arithmetic = true;

    ncnn::ParamDict pd;

    const std::vector<ncnn::Mat> weights;
    if (cpu.op->load_param(pd) || gpu.op->load_param(pd) || !cpu.prepare(weights) || !gpu.prepare(weights))
        return 1;

    // Cover both signs of every finite half, including the largest values.
    ncnn::Mat input(2 * 0x7c00, (size_t)2u);
    if (input.empty()) return 1;
    unsigned short* bits = input;
    for (int i = 0; i < 0x7c00; ++i)
    {
        bits[i] = (unsigned short)i;
        bits[i + 0x7c00] = (unsigned short)(i | 0x8000);
    }
    if (input.empty() || input.elembits() != (precision == Precision::fp32 ? 32 : 16)) return 1;
    ncnn::Mat expected = decode(input, precision).clone();
    if (expected.empty() || cpu.op->forward_inplace(expected, cpu.opt)) return 1;
    const std::vector<ncnn::Mat> inputs = {input};
    const std::vector<ncnn::Mat> reference = {encode(expected, precision)};
    if (reference[0].empty()) return 1;

    ncnn::CudaMat in, out;
    cmd.record_clone(input, in, gpu.opt);
    if (in.empty() || in.elemsize != input.elemsize || gpu.op->forward(in, out, cmd, gpu.opt)
        || out.empty() || out.gpu_data == in.gpu_data || gpu.op->forward_inplace(in, cmd, gpu.opt))
        return 1;
    ncnn::Mat actual[2];
    cmd.record_clone(out, actual[0], gpu.opt);
    cmd.record_clone(in, actual[1], gpu.opt);
    if (cmd.submit_and_wait()) return 1;

    float error = 0.f;
    for (int i = 0; i < 2; ++i)
    {
        const CaseOptions options{precision, i ? Path::inplace : Path::forward};
        const LayerCase c{layer, precision, pd, weights, inputs, reference, options};
        if (!matches(actual[i], reference[0], c, &error)) return 1;
    }
    std::printf("%s %s FP32 gate and FP16 product elements=%d paths=2 max_abs=%.9g\n",
                layer, precision_name(precision), input.w, error);
    return 0;
}

int run()
{
    return test_cuda_swish_shapes()
           || test_cuda_swish_parity()
           || (current_precision() == Precision::fp16 && test_check("FP32 gate and FP16 product", check_fp16_arithmetic));
}

} // namespace test_cuda_swish
#endif // NCNN_CUDA
