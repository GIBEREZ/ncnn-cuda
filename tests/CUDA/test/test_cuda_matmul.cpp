// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "command.h"
#include "common/case_pipeline.h"
#include "gpu.h"

namespace test_cuda_matmul {

using namespace cuda_test;

extern const char layer[] = "MatMul";

static int test_cuda_matmul(int m, int n, int k, int trans_b)
{
    ncnn::ParamDict pd;
    pd.set(0, trans_b);
    const ncnn::Mat a = make_input(ncnn::Mat(k, m), 0.25f);
    const ncnn::Mat b = make_input(trans_b ? ncnn::Mat(k, n) : ncnn::Mat(n, k), 0.25f, 0.f, 13);
    return test_layer(layer, pd, {}, {a, b}, 1, "transB=%d", trans_b);
}

static int test_cuda_matmul_transpose()
{
    return 0
           || test_cuda_matmul(1, 5, 7, 0)
           || test_cuda_matmul(7, 5, 13, 0)
           || test_cuda_matmul(7, 5, 13, 1)
           || test_cuda_matmul(16, 32, 64, 1);
}

static int test_cuda_matmul_batch(const ncnn::Mat& a, const ncnn::Mat& b, int trans_b)
{
    ncnn::ParamDict pd;
    pd.set(0, trans_b);
    return test_layer(layer, pd, {}, {make_input(a, 0.25f), make_input(b, 0.25f, 0.f, 13)}, 1, "transB=%d", trans_b);
}

// The standard runner enables cooperative matrices. Also exercise the
// storage-only route and confirm its FP32 multiplication selection.
static int check_matmul_storage(Precision precision)
{
    ncnn::Option opt = fp32_options();
    opt.use_cuda = true;
    opt.use_fp16_storage = precision == Precision::fp16;
    opt.use_bf16_storage = precision == Precision::bf16;
    opt.use_cooperative_matrix = opt.use_fp16_storage; // FP16 arithmetic remains disabled.
    if (cudaGetDevice(&opt.cuda_device_index) != cudaSuccess) return 1;
    const ncnn::CudaDevice* device = ncnn::get_gpu_device_cuda(opt.cuda_device_index);
    if (!device || !device->is_valid()) return 1;
    ncnn::CudaCompute cmd(device);
    opt.blob_cudaallocator = opt.workspace_cudaallocator = cmd.blob_allocator();
    if (!opt.blob_cudaallocator) return 1;

    ncnn::ParamDict pd;
    pd.set(0, 1);
    const std::vector<ncnn::Mat> weights;
    Pipeline cpu{std::unique_ptr<ncnn::Layer>(ncnn::create_layer_cpu(layer)), fp32_options()};
    Pipeline gpu{std::unique_ptr<ncnn::Layer>(ncnn::create_layer_cuda(layer)), opt};
    if (!cpu.op || !gpu.op) return 1;
    gpu.op->cudadev = device;
    if (cpu.op->load_param(pd) || gpu.op->load_param(pd) || !gpu.op->support_cuda
        || (opt.use_fp16_storage && !gpu.op->support_fp16_storage)
        || (opt.use_bf16_storage && !gpu.op->support_bf16_storage)
        || !cpu.prepare(weights) || !gpu.prepare(weights))
        return 1;

    const std::vector<ncnn::Mat> inputs = {encode(make_input(ncnn::Mat(127, 17), 0.375f, 0.041f), precision),
                                           encode(make_input(ncnn::Mat(127, 33), 0.25f, 0.013f, 19), precision)};
    std::vector<ncnn::Mat> expected(1);
    if (cpu.op->forward({decode(inputs[0], precision), decode(inputs[1], precision)}, expected, cpu.opt))
        return 1;
    expected[0] = encode(expected[0], precision);

    std::vector<ncnn::CudaMat> uploaded(2), output(1);
    for (int i = 0; i < 2; i++)
    {
        cmd.record_clone(inputs[i], uploaded[i], opt);
        if (uploaded[i].empty() || uploaded[i].elemsize != 2u) return 1;
    }
    if (gpu.op->forward(uploaded, output, cmd, opt) || output[0].empty() || output[0].elemsize != 2u)
        return 1;

    ncnn::Mat result;
    cmd.record_clone(output[0], result, opt);
    const CaseOptions options{precision};
    const LayerCase c{layer, precision, pd, weights, inputs, expected, options};
    if (cmd.submit_and_wait() || !matches(result, expected[0], c)) return 1;
    const PrecisionInfo info = cuda_precision(c, opt, false);
    return std::string_view(info.operation) != "FP32" || std::string_view(info.accumulation) != "FP32";
}

int run()
{
    // Cover singleton promotion, odd channel strides, independent 4D
    // broadcasts, split-K vector products, complete tiles and partial tiles.
    using ncnn::Mat;
    return 0
           || test_cuda_matmul_transpose()
           || test_cuda_matmul_batch(Mat(1), Mat(1), 0)
           || test_cuda_matmul_batch(Mat(127), Mat(127), 1)
           || test_cuda_matmul_batch(Mat(128), Mat(256, 128), 0)
           || test_cuda_matmul_batch(Mat(128, 256), Mat(128), 0)
           || test_cuda_matmul_batch(Mat(129), Mat(129, 33, 3), 1)
           || test_cuda_matmul_batch(Mat(31, 17, 3, 5), Mat(31), 0)
           || test_cuda_matmul_batch(Mat(31), Mat(17, 31, 3, 5), 0)
           || test_cuda_matmul_batch(Mat(31, 13, 3), Mat(31, 17, 1, 5), 1)
           || test_cuda_matmul_batch(Mat(31, 13, 1, 5), Mat(17, 31, 3), 0)
           || test_cuda_matmul_batch(Mat(64, 32, 4, 1), Mat(64, 64, 1, 8), 1)
           || test_cuda_matmul_batch(Mat(64, 128, 8), Mat(64, 128, 8), 1)
           || test_cuda_matmul_batch(Mat(128, 128, 8), Mat(64, 128, 8), 0)
           || test_cuda_matmul(127, 128, 255, 0)
           || test_cuda_matmul(128, 256, 128, 1)
           || test_cuda_matmul(256, 256, 256, 0)
           || test_cuda_matmul(256, 256, 256, 1)
           || (current_precision() != Precision::fp32 && test_check("MatMul 16-bit storage with FP32 multiplication", check_matmul_storage));
}

} // namespace test_cuda_matmul
#endif // NCNN_CUDA
