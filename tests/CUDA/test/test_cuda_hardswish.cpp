// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "case_pipeline.h"
#include "command.h"
#include "gpu.h"

#include <cstdio>

namespace test_cuda_hardswish {

using namespace cuda_test;

extern const char layer[] = "HardSwish";

static int test_cuda_hardswish(const ncnn::Mat& a, float alpha, float beta)
{
    ncnn::ParamDict pd;
    pd.set(0, alpha);
    pd.set(1, beta);
    return test_layer(layer, pd, {}, a, "alpha=%g beta=%g", alpha, beta);
}

static int test_cuda_hardswish_alpha_beta()
{
    const ncnn::Mat a = RandomMat(129);
    const ncnn::Mat b = RandomMat(7, 5, 3);

    return 0
           || test_cuda_hardswish(a, 0.2f, 0.5f)
           || test_cuda_hardswish(b, 0.2f, 0.5f)
           || test_cuda_hardswish(a, 0.125f, 0.25f)
           || test_cuda_hardswish(b, 0.125f, 0.25f);
}

static int test_cuda_hardswish_parity()
{
    return 0
           || test_cuda_hardswish(make_input(ncnn::Mat(1), 4.f), 0.2f, 0.5f)
           || test_cuda_hardswish(make_input(ncnn::Mat(124), 4.f), 0.2f, 0.5f)
           || test_cuda_hardswish(make_input(ncnn::Mat(127), 4.f), 0.2f, 0.5f)
           || test_cuda_hardswish(make_input(ncnn::Mat(128), 4.f), 0.2f, 0.5f)
           || test_cuda_hardswish(make_input(ncnn::Mat(15, 24), 4.f), 0.2f, 0.5f)
           || test_cuda_hardswish(make_input(ncnn::Mat(17, 12), 4.f), 0.2f, 0.5f)
           || test_cuda_hardswish(make_input(ncnn::Mat(19, 15), 4.f), 0.2f, 0.5f)
           || test_cuda_hardswish(make_input(ncnn::Mat(3, 5, 13), 4.f), 0.2f, 0.5f)
           || test_cuda_hardswish(make_input(ncnn::Mat(5, 7, 24), 4.f), 0.2f, 0.5f)
           || test_cuda_hardswish(make_input(ncnn::Mat(7, 9, 12), 4.f), 0.2f, 0.5f)
           || test_cuda_hardswish(make_input(ncnn::Mat(3, 4, 5, 13), 4.f), 0.2f, 0.5f)
           || test_cuda_hardswish(make_input(ncnn::Mat(5, 6, 7, 24), 4.f), 0.2f, 0.5f)
           || test_cuda_hardswish(make_input(ncnn::Mat(7, 8, 9, 12), 4.f), 0.2f, 0.5f)
           || test_cuda_hardswish(make_input(ncnn::Mat(129), 4.f), 0.2f, 0.5f)
           || test_cuda_hardswish(make_input(ncnn::Mat(257), 4.f), 0.2f, 0.5f)
           || test_cuda_hardswish(make_input(ncnn::Mat(100000), 4.f), 0.2f, 0.5f)
           || test_cuda_hardswish(make_input(ncnn::Mat(56, 56, 64), 4.f), 0.2f, 0.5f)
           || test_cuda_hardswish(make_input(ncnn::Mat(28, 28, 128), 4.f), 0.2f, 0.5f)
           || test_cuda_hardswish(make_input(ncnn::Mat(56, 56, 64), 4.f), 0.166667f, 0.5f)
           || test_cuda_hardswish(make_input(ncnn::Mat(257), 4.f), 1.f / 6.f, 0.5f)
           || test_cuda_hardswish(make_input(ncnn::Mat(257), 4.f), 0.5f, -0.25f)
           || test_cuda_hardswish(make_input(ncnn::Mat(257), 4.f), 0.f, 0.5f);
}

// The scalar CPU implementation tests lower before upper. The x86 SIMD and
// Vulkan implementations use a clamp, which differs for negative slopes.
static int check_nonpositive_slope(Precision precision)
{
    int index;
    if (cudaGetDevice(&index) != cudaSuccess) return 1;
    const ncnn::CudaDevice* device = ncnn::get_gpu_device_cuda(index);
    if (!device || !device->is_valid()) return 1;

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
    gpu.opt.use_fp16_arithmetic = false;

    ncnn::ParamDict pd;
    pd.set(0, -0.25f);
    pd.set(1, 0.5f);
    const std::vector<ncnn::Mat> weights;
    if (cpu.op->load_param(pd) || gpu.op->load_param(pd) || !cpu.prepare(weights) || !gpu.prepare(weights))
        return 1;

    const ncnn::Mat input = encode(make_input(ncnn::Mat(257), 8.f), precision);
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
    std::printf("%s %s negative slopes vs scalar CPU elements=%d paths=2 max_abs=%.9g\n",
                layer, precision_name(precision), input.w, error);
    return 0;
}

int run()
{
    return test_cuda_hardswish_alpha_beta()
           || test_cuda_hardswish_parity()
           || test_check("negative slopes vs scalar CPU", check_nonpositive_slope);
}

} // namespace test_cuda_hardswish
#endif // NCNN_CUDA
