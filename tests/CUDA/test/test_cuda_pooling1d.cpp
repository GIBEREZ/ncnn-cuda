// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "command.h"
#include "gpu.h"
#include "modelbin.h"

#include <cstdio>
#include <memory>

namespace test_cuda_pooling1d {

using namespace cuda_test;

extern const char layer[] = "Pooling1D";

struct Probe
{
    int width, kernel, stride, average, global;
    int algorithm;
};

static const char* const algorithms[] = {"general", "pairs-max", "pairs-avg", "global-max", "global-avg", "packed-max"};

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
        ncnn::Mat input(probe.width, 1);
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
        {137, 1, 1, 0, 0, 0},
        {15, 2, 2, 0, 0, 0},
        {16, 2, 2, 0, 0, 1},
        {16, 2, 2, 1, 0, 2},
        {16, 2, 1, 0, 0, 0},
        {256, 1, 1, 0, 1, 3},
        {256, 1, 1, 1, 1, 4},
        {17, 3, 1, 0, 0, 0},
    };
    const Probe byte_probes[] = {
        {13, 1, 1, 0, 0, 0},
        {14, 2, 2, 0, 0, 1},
        {15, 2, 2, 0, 0, 0},
        {16, 2, 2, 0, 0, 5},
        {17, 2, 2, 0, 0, 0},
        {18, 2, 2, 0, 0, 1},
        {16, 2, 1, 0, 0, 0},
        {256, 1, 1, 0, 1, 3},
        {17, 3, 1, 0, 0, 0},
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

static int test_pooling1d(const ncnn::Mat& input, int type, int kernel, int stride, int pad, int mode,
                            int include_pad, bool global = false, int outw = 0, bool asymmetric = false)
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
    if (asymmetric)
    {
        pd.set(14, 0);
    }
    return test_layer(layer, pd, {}, input, "type=%d k=%d stride=%d pad=%d mode=%d include=%d global=%d adaptive=%d asymmetric=%d",
               type, kernel, stride, pad, mode, include_pad, (int)global, outw, (int)asymmetric);
}

static ncnn::Mat codes(int w, int h, bool negative = false)
{
    ncnn::Mat input(w, h, (size_t)1u);
    for (int y = 0; y < h; ++y)
    {
        signed char* ptr = input.row<signed char>(y);
        for (int x = 0; x < w; ++x)
            ptr[x] = y == 0 ? (signed char)-128 : (signed char)((x * 97 + y * 31) % (negative ? 128 : 256) - 128);
    }
    return input;
}

int run()
{
    if (current_precision() == Precision::int8)
    {
        const ncnn::Mat negative = codes(18, 5, true);
        return 0
               || test_pooling1d(codes(1, 1), 0, 1, 1, 0, 1, 0)
               || test_pooling1d(codes(256, 3), 0, 1, 1, 0, 1, 0)
               || test_pooling1d(codes(256, 4), 0, 2, 2, 0, 1, 0)
               || test_pooling1d(codes(258, 3), 0, 2, 2, 0, 1, 0)
               || test_pooling1d(codes(19, 7), 0, 2, 2, 0, 1, 0)
               || test_pooling1d(negative, 0, 3, 2, 1, 0, 0)
               || test_pooling1d(negative, 0, 3, 2, 1, 1, 0, false, 0, true)
               || test_pooling1d(negative, 0, 3, 2, 0, 2, 0)
               || test_pooling1d(negative, 0, 3, 2, 0, 3, 0)
               || test_pooling1d(negative, 0, 2, 1, 3, 1, 0)
               || test_pooling1d(negative, 0, 0, 1, 0, 0, 0, true)
               || test_pooling1d(codes(4097, 64), 0, 0, 1, 0, 0, 0, true)
               || test_pooling1d(negative, 0, 0, 1, 0, 0, 0, false, 23)
               || test_pooling1d(negative, 0, 0, 1, 0, 0, 0, false, 7)
               || test_pooling1d(negative, 0, 0, 1, 0, 0, 0, false, 18)
               || test_pooling1d(codes(8192, 64), 0, 2, 2, 0, 1, 0)
               || test_pooling1d(codes(4098, 64), 0, 2, 2, 0, 1, 0)
               || test_pooling1d(codes(4097, 64, true), 0, 3, 2, 1, 0, 0)
               || test_pooling1d(codes(4096, 64, true), 0, 3, 2, 0, 2, 0)
               || test_pooling1d(codes(4096, 64, true), 0, 3, 2, 0, 3, 0)
               || test_pooling1d(codes(4097, 64), 0, 0, 1, 0, 0, 0, false, 257)
               || test_check("two-stream forward and storage guards", check_streams);
    }

    return 0
           || test_pooling1d(RandomMat(1, 1), 0, 1, 1, 0, 1, 0)
           || test_pooling1d(RandomMat(256, 4), 0, 2, 2, 0, 1, 0)
           || test_pooling1d(RandomMat(258, 3), 1, 2, 2, 0, 1, 0)
           || test_pooling1d(RandomMat(19, 7), 0, 3, 2, 1, 0, 0)
           || test_pooling1d(RandomMat(19, 7), 1, 3, 2, 1, 0, 0)
           || test_pooling1d(RandomMat(19, 7), 1, 3, 2, 1, 0, 1)
           || test_pooling1d(RandomMat(19, 7), 0, 3, 2, 1, 1, 0)
           || test_pooling1d(RandomMat(19, 7), 1, 3, 2, 1, 1, 0)
           || test_pooling1d(RandomMat(19, 7), 1, 3, 2, 1, 1, 1)
           || test_pooling1d(RandomMat(19, 7), 0, 3, 2, 0, 2, 0)
           || test_pooling1d(RandomMat(19, 7), 1, 3, 2, 0, 2, 0)
           || test_pooling1d(RandomMat(19, 7), 1, 3, 2, 0, 2, 1)
           || test_pooling1d(RandomMat(19, 7), 0, 3, 2, 0, 3, 0)
           || test_pooling1d(RandomMat(19, 7), 1, 3, 2, 0, 3, 0)
           || test_pooling1d(RandomMat(19, 7), 1, 3, 2, 0, 3, 1)
           || test_pooling1d(RandomMat(19, 7), 1, 3, 2, 1, 0, 0, false, 0, true)
           || test_pooling1d(RandomMat(19, 7), 0, 3, 2, 1, 1, 0, false, 0, true)
           || test_pooling1d(RandomMat(19, 7), 0, 0, 1, 0, 0, 0, true)
           || test_pooling1d(RandomMat(19, 7), 1, 0, 1, 0, 0, 0, true)
           || test_pooling1d(RandomMat(4097, 64), 1, 0, 1, 0, 0, 0, true)
           || test_pooling1d(RandomMat(19, 7), 0, 0, 1, 0, 0, 0, false, 23)
           || test_pooling1d(RandomMat(19, 7), 1, 0, 1, 0, 0, 0, false, 7)
           || test_pooling1d(RandomMat(19, 7), 1, 0, 1, 0, 0, 0, false, 19)
           || test_pooling1d(RandomMat(19, 7), 0, 3, 1, 0, 2, 0)
           || test_pooling1d(RandomMat(19, 7), 1, 3, 1, 0, 2, 1)
           || test_pooling1d(RandomMat(8192, 64), 0, 2, 2, 0, 1, 0)
           || test_pooling1d(RandomMat(4097, 64), 1, 3, 2, 1, 0, 0)
           || test_pooling1d(RandomMat(4097, 64), 0, 3, 2, 0, 3, 0)
           || test_pooling1d(RandomMat(4097, 64), 1, 3, 1, 0, 2, 1)
           || test_pooling1d(RandomMat(4097, 64), 0, 0, 1, 0, 0, 0, true)
           || test_pooling1d(RandomMat(4097, 64), 1, 0, 1, 0, 0, 0, false, 257)
           || test_pooling1d(RandomMat(8192, 64), 1, 2, 2, 0, 1, 0)
           || test_check("two-stream forward", check_streams);
}

} // namespace test_cuda_pooling1d
#endif // NCNN_CUDA
