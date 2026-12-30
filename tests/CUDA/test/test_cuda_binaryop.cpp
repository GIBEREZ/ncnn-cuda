// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "command.h"
#include "gpu.h"
#include <cstdio>
#include <memory>

namespace test_cuda_binaryop {

using namespace cuda_test;

extern const char layer[] = "BinaryOp";

static int test_cuda_binaryop(const ncnn::Mat& a, const ncnn::Mat& b, int op)
{
    ncnn::ParamDict pd;
    pd.set(0, op);
    const int ret = test_layer(layer, pd, {}, {a, b}, 1, "op=%d", op);
    if (ret)
    {
        // A Vulkan failure in the dynamic case short-circuits test_layer.
        // Also diagnose the hinted call and keep the original failure visible.
        const CaseOptions options{current_precision(), Path::forward, true, false};
        const auto hinted = run_layer(layer, pd, {}, {a, b}, 1, options);
        const auto status = [](Status s) { return s == Status::passed ? "PASS" : s == Status::failed ? "FAIL" : "UNAVAILABLE"; };
        std::fprintf(stderr, "BinaryOp diagnostic %s op=%d hint=1 CPU=%s CUDA=%s Vulkan=%s stream=%s storage=%s max_abs=%.9g\n",
                     precision_name(options.precision), op, status(hinted.cpu.status), status(hinted.cuda.status), status(hinted.vulkan.status),
                     hinted.first.stream.c_str(), hinted.info.storage.c_str(), hinted.cuda.max_abs_error);
    }
    return ret;
}

static int test_cuda_binaryop_operation()
{
    const ncnn::Mat a = RandomMat(7, 5, 3);
    const ncnn::Mat b = make_input(ncnn::Mat(7, 5, 3), 0.25f, 1.f);

    return 0
           || test_cuda_binaryop(a, b, 0)
           || test_cuda_binaryop(a, b, 1)
           || test_cuda_binaryop(a, b, 2)
           || test_cuda_binaryop(a, b, 3)
           || test_cuda_binaryop(a, b, 4)
           || test_cuda_binaryop(a, b, 5);
}

static int test_cuda_binaryop_broadcast()
{
    return 0
           || test_cuda_binaryop(RandomMat(7, 5, 3), RandomMat(1), 0)
           || test_cuda_binaryop(RandomMat(7, 5, 3), RandomMat(1, 1, 3), 2);
}

static int test_cuda_binaryop_dispatch()
{
    const auto a = make_input(ncnn::Mat(64, 5, 7), 0.5f, 1.25f);
    const auto b = make_input(ncnn::Mat(1, 1, 7), 0.25f, 1.25f);
    const auto row = make_input(ncnn::Mat(1, 5, 7), 0.25f, 1.25f);
    int ret = 0;
    for (int op = 0; op <= 18; ++op)
    {
        ret |= test_cuda_binaryop(a, b, op);
        ret |= test_cuda_binaryop(row, a, op);
    }

    // A one-dimensional input matching both width and channels selects channels.
    ret |= test_cuda_binaryop(RandomMat(9, 7, 9), RandomMat(9), 1);
    ret |= test_cuda_binaryop(RandomMat(63, 9, 3), RandomMat(1, 9, 3), 2);
    ret |= test_cuda_binaryop(RandomMat(65, 9, 3), RandomMat(65, 1, 1), 7);
    ret |= test_cuda_binaryop(RandomMat(5, 7), RandomMat(64, 5, 7), 1);
    ret |= test_cuda_binaryop(RandomMat(65, 5, 3, 7), RandomMat(5, 3, 7), 0);
    ret |= test_cuda_binaryop(RandomMat(64, 1, 3, 7), RandomMat(1, 5, 1, 7), 1);
    ret |= test_cuda_binaryop(RandomMat(1), RandomMat(1), 0);
    ret |= test_cuda_binaryop(RandomMat(31), RandomMat(31, 5), 0);
    ret |= test_cuda_binaryop(RandomMat(17, 7), RandomMat(7), 1);
    ret |= test_cuda_binaryop(RandomMat(64, 9, 3, 7), RandomMat(3, 7), 2);
    ret |= test_cuda_binaryop(RandomMat(64, 9, 3, 7), RandomMat(1, 9, 3, 7), 0);
    ret |= test_cuda_binaryop(RandomMat(128, 65, 3), RandomMat(128, 1, 1), 2);
    ret |= test_cuda_binaryop(RandomMat(64, 7, 9), RandomMat(64, 7, 1), 0);
    ret |= test_cuda_binaryop(RandomMat(64, 7, 9), RandomMat(64, 7, 9), 0);
    ret |= test_cuda_binaryop(RandomMat(64, 7, 9), RandomMat(64, 7, 9), 2);
    ret |= test_cuda_binaryop(RandomMat(55, 57, 8), RandomMat(55, 57, 8), 0);

    for (int op = 0; op <= 18; ++op)
    {
        ncnn::ParamDict pd;
        pd.set(0, op);
        pd.set(1, 1);
        pd.set(2, 0.5f);
        ret |= test_layer(layer, pd, {}, make_input(ncnn::Mat(17, 13, 5), 0.5f, 1.f), "op=%d scalar=0.5", op);
    }
    return ret;
}

// The common FP16 suite enables storage only. Exercise the explicit arithmetic
// option on exactly representable scalar, vector and broadcast operations.
static int test_cuda_binaryop_fp16_arithmetic(Precision precision)
{
    int index;
    if (cudaGetDevice(&index) != cudaSuccess)
        return 1;
    const auto* device = ncnn::get_gpu_device_cuda(index);
    if (!device || !device->is_valid() || !device->info.support_fp16_arithmetic())
        return 1;

    ncnn::CudaCompute cmd(device);
    ncnn::Option opt = fp32_options();
    opt.use_cuda = true;
    opt.cuda_device_index = index;
    opt.use_fp16_storage = true;
    opt.use_fp16_arithmetic = true;
    opt.blob_cudaallocator = opt.workspace_cudaallocator = cmd.blob_allocator();
    if (!opt.blob_cudaallocator)
        return 1;

    for (int op : {0, 1, 2, 3, 7, 8})
    {
        for (int rhs_width : {0, 1, 64})
        {
            const bool scalar = rhs_width == 0;
            std::unique_ptr<ncnn::Layer> cpu(ncnn::create_layer_naive(layer));
            std::unique_ptr<ncnn::Layer> gpu(ncnn::create_layer_cuda(layer));
            if (!cpu || !gpu)
                return 1;
            gpu->cudadev = device;
            ncnn::ParamDict pd;
            pd.set(0, op);
            pd.set(1, int(scalar));
            pd.set(2, 0.5f);
            if (cpu->load_param(pd) || gpu->load_param(pd) || !gpu->support_cuda || (scalar && !gpu->support_inplace))
                return 1;

            const int width = scalar ? 65 : 64;
            const int count = scalar ? 1 : 2;
            std::vector<ncnn::Mat> inputs(count), encoded(count), reference(1);
            std::vector<ncnn::CudaMat> blobs(count), result(1);
            for (int k = 0; k < count; ++k)
            {
                inputs[k].create(k ? rhs_width : width, 5, 3);
                for (int q = 0; q < 3; ++q)
                {
                    float* ptr = inputs[k].channel(q);
                    for (int i = 0; i < inputs[k].w * 5; ++i)
                        ptr[i] = (i % 2 ? 1.f : -1.f) * float(1 << ((i + q + k) % 4));
                }
                encoded[k] = encode(inputs[k], precision);
                cmd.record_clone(encoded[k], blobs[k], opt);
                if (blobs[k].empty() || blobs[k].elemsize != 2u)
                    return 1;
            }

            if (scalar)
            {
                reference[0] = inputs[0].clone();
                if (cpu->forward_inplace(reference[0], fp32_options()) || gpu->forward(blobs[0], result[0], cmd, opt)
                    || gpu->forward_inplace(blobs[0], cmd, opt))
                    return 1;
                result.push_back(blobs[0]);
            }
            else if (cpu->forward(inputs, reference, fp32_options()) || gpu->forward(blobs, result, cmd, opt))
                return 1;

            std::vector<ncnn::Mat> outputs(result.size());
            for (size_t i = 0; i < result.size(); ++i)
                cmd.record_clone(result[i], outputs[i], opt);
            if (cmd.submit_and_wait())
                return 1;
            for (const auto& raw : outputs)
            {
                if (raw.empty() || raw.dims != 3 || raw.w != width || raw.h != 5 || raw.c != 3 || raw.elemsize != 2u)
                    return 1;
                const auto values = decode(raw, precision);
                if (values.empty())
                    return 1;
                for (int q = 0; q < 3; ++q)
                {
                    const float* actual = values.channel(q);
                    const float* expected = reference[0].channel(q);
                    for (int i = 0; i < width * 5; ++i)
                        if (actual[i] != expected[i])
                            return 1;
                }
            }
        }
    }
    return 0;
}

int run()
{
    return 0
           || test_cuda_binaryop_operation()
           || test_cuda_binaryop_broadcast()
           || (current_precision() == Precision::fp16 && test_check("FP16 arithmetic", test_cuda_binaryop_fp16_arithmetic))
           || test_cuda_binaryop_dispatch();
}

} // namespace test_cuda_binaryop
#endif // NCNN_CUDA
