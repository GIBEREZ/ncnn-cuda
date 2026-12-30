// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "command.h"
#include "gpu.h"
#include "modelbin.h"

#include <cstdio>
#include <memory>

namespace test_cuda_pooling3d {

using namespace cuda_test;

extern const char layer[] = "Pooling3D";

struct Probe
{
    int width, kernel, stride, average, global;
    int algorithm;
};

static const char* const algorithms[] = {"general", "pairs-max", "pairs-avg", "global-max", "global-avg", "cube", "packed-max"};

// Verify a preallocated forward contributes exactly one kernel to each
// command's graph, then interleave real work with distinct data on both streams.
static int check_probe(Precision precision, const Probe& probe, void*& entry)
{
    int index;
    if (cudaGetDevice(&index) != cudaSuccess)
        return 1;
    const ncnn::CudaDevice* device = ncnn::get_gpu_device_cuda(index);
    std::unique_ptr<ncnn::Layer> cpu(ncnn::create_layer_naive(layer));
    std::unique_ptr<ncnn::Layer> gpu(ncnn::create_layer_cuda(layer));
    if (!device || !device->is_valid() || !cpu || !gpu)
        return 1;
    gpu->cudadev = device;
    ncnn::ParamDict pd;
    pd.set(0, probe.average);
    pd.set(1, probe.kernel);
    pd.set(2, probe.stride);
    pd.set(4, probe.global);
    pd.set(5, 1);
    if (cpu->load_param(pd) || gpu->load_param(pd) || !gpu->support_cuda || gpu->support_inplace)
        return 1;
    const bool bytes = precision == Precision::int8;
    if (bytes && !gpu->support_int8_storage)
        return 1;
    ncnn::Option opt = fp32_options();
    opt.use_int8_inference = opt.use_int8_storage = bytes;
    opt.cuda_device_index = index;
    opt.use_cuda = true;
    opt.use_fp16_storage = precision == Precision::fp16;
    opt.use_bf16_storage = precision == Precision::bf16;

    ncnn::CudaCompute first(device), second(device);
    ncnn::CudaCompute* commands[] = {&first, &second};
    cudaStream_t streams[2] = {};
    ncnn::Mat reference[2], actual[2];
    ncnn::CudaMat inputs[2], outputs[2];
    for (int i = 0; i < 2; ++i)
    {
        auto& cmd = *commands[i];
        if (cmd.get_stream(streams[i]) || !streams[i] || streams[i] == cudaStreamLegacy || streams[i] == cudaStreamPerThread)
            return 1;
        opt.blob_cudaallocator = opt.workspace_cudaallocator = cmd.blob_allocator();
        if (!opt.blob_cudaallocator)
            return 1;
        ncnn::Mat input(probe.width, 8, 4, 1);
        for (int j = 0; j < input.w * input.h * input.d; ++j)
            input[j] = bytes ? (float)((j + 43 * i) % 127 - 127) : ((j + 13 * i) % 31 - 15) / 8.f;
        if (cpu->forward(input, reference[i], fp32_options()))
            return 1;
        cmd.record_clone(encode(input, precision), inputs[i], opt);
        reference[i] = encode(reference[i], precision);
        outputs[i].create_like(reference[i], opt.blob_cudaallocator);
        if (outputs[i].empty() || cmd.submit_and_wait())
            return 1;
    }
    if (streams[0] == streams[1] || inputs[0].gpu_data == inputs[1].gpu_data)
        return 1;

    for (int i = 0; i < 2; ++i)
    {
        auto& cmd = *commands[i];
        opt.blob_cudaallocator = opt.workspace_cudaallocator = cmd.blob_allocator();
        if (cudaStreamBeginCapture(streams[i], cudaStreamCaptureModeThreadLocal) != cudaSuccess)
            return 1;
        const int ret = gpu->forward(inputs[i], outputs[i], cmd, opt);
        cudaGraph_t graph = nullptr;
        const cudaError_t end = cudaStreamEndCapture(streams[i], &graph);
        size_t count = 0;
        cudaGraphNode_t node = nullptr;
        cudaGraphNodeType type{};
        cudaKernelNodeParams params{};
        const bool captured = !ret && end == cudaSuccess && graph
                              && cudaGraphGetNodes(graph, nullptr, &count) == cudaSuccess && count == 1
                              && cudaGraphGetNodes(graph, &node, &count) == cudaSuccess
                              && cudaGraphNodeGetType(node, &type) == cudaSuccess && type == cudaGraphNodeTypeKernel
                              && cudaGraphKernelNodeGetParams(node, &params) == cudaSuccess && params.func;
        if (!graph || cudaGraphDestroy(graph) != cudaSuccess || !captured || (entry && params.func != entry))
            return 1;
        entry = params.func;
    }
    for (int i = 0; i < 2; ++i)
    {
        auto& cmd = *commands[i];
        opt.blob_cudaallocator = opt.workspace_cudaallocator = cmd.blob_allocator();
        if (gpu->forward(inputs[i], outputs[i], cmd, opt))
            return 1;
        cmd.record_clone(outputs[i], actual[i], opt);
    }
    for (int i = 0; i < 2; ++i)
    {
        if (commands[i]->submit_and_wait() || actual[i].elemsize != (bytes ? 1u : precision == Precision::fp32 ? 4u : 2u))
            return 1;
        const ncnn::Mat result = decode(actual[i], precision);
        const ncnn::Mat ref = decode(reference[i], precision);
        if (result.empty() || result.dims != ref.dims || result.w != ref.w || result.h != ref.h || result.d != ref.d || result.c != ref.c)
            return 1;
        for (int q = 0; q < ref.c; ++q)
        {
            const float* actual_data = result.channel(q);
            const float* expected = ref.channel(q);
            for (int j = 0; j < ref.w * ref.h * ref.d; ++j)
                if (actual_data[j] != expected[j])
                    return 1;
        }
    }
    if (bytes)
    {
        ncnn::CudaMat rejected;
        opt.use_int8_storage = false;
        if (gpu->forward(inputs[0], rejected, first, opt) == 0 || !rejected.empty())
            return 1;
        opt.use_int8_storage = true;
        pd.set(0, 1);
        if (gpu->load_param(pd) || gpu->support_int8_storage || gpu->forward(inputs[0], rejected, first, opt) == 0 || !rejected.empty())
            return 1;
    }
    const char* symbol = "unavailable";
#if CUDART_VERSION >= 13000
    if (cudaFuncGetName(&symbol, entry) != cudaSuccess)
        return 1;
#endif
    std::printf("%s %s streams=%p,%p dispatch=%s entry=%p ", layer, precision_name(precision),
                (void*)streams[0], (void*)streams[1], algorithms[probe.algorithm], entry);
    std::printf("w=%d k=%d stride=%d avg=%d global=%d", probe.width, probe.kernel, probe.stride, probe.average, probe.global);
    std::printf(" CPU checks=2 kernel=%s\n", symbol);
    return 0;
}

static int check_streams(Precision precision)
{
    const Probe probes[] = {
        {13, 1, 1, 0, 0, 0},
        {15, 2, 2, 0, 0, 0},
        {16, 2, 2, 0, 0, 1},
        {16, 2, 2, 1, 0, 2},
        {16, 2, 1, 0, 0, 0},
        {256, 1, 1, 0, 1, 3},
        {256, 1, 1, 1, 1, 4},
        {17, 3, 1, 0, 0, 5},
    };
    const Probe byte_probes[] = {
        {13, 1, 1, 0, 0, 0},
        {14, 2, 2, 0, 0, 1},
        {15, 2, 2, 0, 0, 0},
        {16, 2, 2, 0, 0, 6},
        {17, 2, 2, 0, 0, 0},
        {18, 2, 2, 0, 0, 1},
        {16, 2, 1, 0, 0, 0},
        {256, 1, 1, 0, 1, 3},
        {17, 3, 1, 0, 0, 5},
    };
    const bool bytes = precision == Precision::int8;
    const Probe* selected = bytes ? byte_probes : probes;
    const size_t count = bytes ? sizeof(byte_probes) / sizeof(Probe) : sizeof(probes) / sizeof(Probe);
    void* entries[sizeof(algorithms) / sizeof(algorithms[0])] = {};
    for (size_t i = 0; i < count; ++i)
    {
        const Probe& probe = selected[i];
        if (check_probe(precision, probe, entries[probe.algorithm]))
            return 1;
    }
    // Repeated fallback probes must use the same entry, and all specialized
    // algorithms must resolve to distinct captured functions.
    for (size_t i = 0; i < count; ++i)
    {
        const Probe& probe = selected[i];
        void* entry = entries[probe.algorithm];
        int hits = 0;
        for (void* other : entries)
            hits += entry == other;
        if (!entry || hits != 1)
            return 1;
    }
    return 0;
}

static int test_pooling3d(const ncnn::Mat& input, int type, int kernel, int stride, int pad, int mode,
                            int include_pad, bool global = false, int outw = 0, int outh = 0, int outd = 0, bool asymmetric = false)
{
    ncnn::ParamDict pd;
    pd.set(0, type);
    pd.set(1, kernel);
    pd.set(2, stride);
    pd.set(3, pad);
    pd.set(4, (int)global);
    pd.set(5, mode);
    pd.set(6, include_pad);
    pd.set(7, (int)(outw != 0));
    pd.set(8, outw);
    pd.set(18, outh);
    pd.set(28, outd);
    if (asymmetric)
    {
        pd.set(14, 0);
        pd.set(11, 2);
        pd.set(21, 3);
        pd.set(12, 1);
        pd.set(22, 2);
        pd.set(13, 0);
        pd.set(15, 1);
        pd.set(23, 1);
        pd.set(16, 0);
    }
    return test_layer(layer, pd, {}, input, "type=%d k=%d stride=%d pad=%d mode=%d include=%d global=%d adaptive=%dx%dx%d asymmetric=%d",
               type, kernel, stride, pad, mode, include_pad, (int)global, outw, outh, outd, (int)asymmetric);
}

static ncnn::Mat codes(int w, int h, int d, int c, bool negative = false)
{
    ncnn::Mat input(w, h, d, c, (size_t)1u);
    for (int q = 0; q < c; ++q)
    {
        signed char* ptr = input.channel(q);
        for (int i = 0; i < w * h * d; ++i)
            ptr[i] = q == 0 ? (signed char)-128 : (signed char)((i * 97 + q * 31) % (negative ? 128 : 256) - 128);
        // Positive channel padding must never contribute to the max.
        for (size_t i = (size_t)w * h * d; i < input.cstep; ++i)
            ptr[i] = 127;
    }
    return input;
}

int run()
{
    if (current_precision() == Precision::int8)
    {
        const ncnn::Mat negative = codes(8, 6, 4, 5, true);
        return 0
               || test_pooling3d(codes(1, 1, 1, 1), 0, 1, 1, 0, 1, 0)
               || test_pooling3d(codes(13, 5, 5, 3), 0, 1, 1, 0, 1, 0)
               || test_pooling3d(codes(16, 12, 8, 4), 0, 2, 2, 0, 1, 0)
               || test_pooling3d(codes(18, 14, 6, 3), 0, 2, 2, 0, 1, 0)
               || test_pooling3d(codes(9, 7, 5, 3), 0, 2, 2, 0, 1, 0)
               || test_pooling3d(negative, 0, 3, 2, 1, 0, 0)
               || test_pooling3d(negative, 0, 3, 2, 1, 1, 0, false, 0, 0, 0, true)
               || test_pooling3d(negative, 0, 3, 2, 0, 2, 0)
               || test_pooling3d(negative, 0, 3, 2, 0, 3, 0)
               || test_pooling3d(negative, 0, 2, 1, 3, 1, 0)
               || test_pooling3d(negative, 0, 0, 1, 0, 0, 0, true)
               || test_pooling3d(codes(31, 25, 9, 16), 0, 0, 1, 0, 0, 0, true)
               || test_pooling3d(negative, 0, 0, 1, 0, 0, 0, false, 13, 9, 8)
               || test_pooling3d(negative, 0, 0, 1, 0, 0, 0, false, 4, -233, 3)
               || test_pooling3d(negative, 0, 0, 1, 0, 0, 0, false, -233, -233, -233)
               || test_pooling3d(codes(48, 40, 16, 16), 0, 2, 2, 0, 1, 0)
               || test_pooling3d(codes(34, 30, 14, 16), 0, 2, 2, 0, 1, 0)
               || test_pooling3d(codes(31, 25, 9, 16, true), 0, 3, 2, 1, 0, 0)
               || test_pooling3d(codes(32, 24, 10, 16, true), 0, 3, 2, 0, 2, 0)
               || test_pooling3d(codes(32, 24, 10, 16, true), 0, 3, 2, 0, 3, 0)
               || test_pooling3d(codes(31, 25, 9, 16), 0, 0, 1, 0, 0, 0, false, 7, 5, 3)
               || test_check("two-stream forward and storage guards", check_streams);
    }

    return 0
           || test_pooling3d(RandomMat(1, 1, 1, 1), 0, 1, 1, 0, 1, 0)
           || test_pooling3d(RandomMat(16, 12, 8, 4), 0, 2, 2, 0, 1, 0)
           || test_pooling3d(RandomMat(18, 14, 6, 3), 1, 2, 2, 0, 1, 0)
           || test_pooling3d(RandomMat(9, 8, 7, 5), 0, 3, 2, 1, 0, 0)
           || test_pooling3d(RandomMat(9, 8, 7, 5), 1, 3, 2, 1, 0, 0)
           || test_pooling3d(RandomMat(9, 8, 7, 5), 1, 3, 2, 1, 0, 1)
           || test_pooling3d(RandomMat(9, 8, 7, 5), 0, 3, 2, 1, 1, 0)
           || test_pooling3d(RandomMat(9, 8, 7, 5), 1, 3, 2, 1, 1, 0)
           || test_pooling3d(RandomMat(9, 8, 7, 5), 1, 3, 2, 1, 1, 1)
           || test_pooling3d(RandomMat(9, 8, 7, 5), 0, 3, 2, 0, 2, 0)
           || test_pooling3d(RandomMat(9, 8, 7, 5), 1, 3, 2, 0, 2, 0)
           || test_pooling3d(RandomMat(9, 8, 7, 5), 1, 3, 2, 0, 2, 1)
           || test_pooling3d(RandomMat(9, 8, 7, 5), 0, 3, 2, 0, 3, 0)
           || test_pooling3d(RandomMat(9, 8, 7, 5), 1, 3, 2, 0, 3, 0)
           || test_pooling3d(RandomMat(9, 8, 7, 5), 1, 3, 2, 0, 3, 1)
           || test_pooling3d(RandomMat(9, 8, 7, 5), 1, 3, 2, 1, 0, 0, false, 0, 0, 0, true)
           || test_pooling3d(RandomMat(9, 8, 7, 5), 0, 3, 2, 1, 1, 0, false, 0, 0, 0, true)
           || test_pooling3d(RandomMat(9, 8, 7, 5), 0, 0, 1, 0, 0, 0, true)
           || test_pooling3d(RandomMat(9, 8, 7, 5), 1, 0, 1, 0, 0, 0, true)
           || test_pooling3d(RandomMat(31, 25, 9, 16), 1, 0, 1, 0, 0, 0, true)
           || test_pooling3d(RandomMat(9, 8, 7, 5), 0, 0, 1, 0, 0, 0, false, 13, 9, 8)
           || test_pooling3d(RandomMat(9, 8, 7, 5), 1, 0, 1, 0, 0, 0, false, 4, -233, 3)
           || test_pooling3d(RandomMat(9, 8, 7, 5), 1, 0, 1, 0, 0, 0, false, -233, -233, -233)
           || test_pooling3d(RandomMat(9, 8, 7, 5), 0, 3, 1, 0, 2, 0)
           || test_pooling3d(RandomMat(9, 8, 7, 5), 1, 3, 1, 0, 2, 1)
           || test_pooling3d(RandomMat(8, 6, 4, 3), 0, 3, 2, 0, 3, 0)
           || test_pooling3d(RandomMat(8, 6, 4, 3), 1, 3, 2, 0, 3, 0)
           || test_pooling3d(RandomMat(48, 40, 16, 16), 0, 2, 2, 0, 1, 0)
           || test_pooling3d(RandomMat(31, 25, 9, 16), 1, 3, 2, 1, 0, 0)
           || test_pooling3d(RandomMat(31, 25, 9, 16), 0, 3, 2, 0, 3, 0)
           || test_pooling3d(RandomMat(31, 25, 9, 16), 1, 3, 1, 0, 2, 1)
           || test_pooling3d(RandomMat(31, 25, 9, 16), 0, 0, 1, 0, 0, 0, true)
           || test_pooling3d(RandomMat(31, 25, 9, 16), 1, 0, 1, 0, 0, 0, false, 7, 5, 3)
           || test_pooling3d(RandomMat(48, 40, 16, 16), 1, 2, 2, 0, 1, 0)
           || test_check("two-stream forward", check_streams);
}

} // namespace test_cuda_pooling3d
#endif // NCNN_CUDA
