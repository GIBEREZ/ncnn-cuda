// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "command.h"
#include "gpu.h"
#include "modelbin.h"

#include <cstdio>
#include <memory>

namespace test_cuda_deconvolutiondepthwise3d {

using namespace cuda_test;

extern const char layer[] = "DeconvolutionDepthWise3D";

struct Probe
{
    int width, kernel, stride, dilation;
    int algorithm;
};

static const char* const algorithms[] = {"general", "pointwise4", "cube-s1", "cube-s2", "nonoverlap"};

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
    const int count = probe.kernel * probe.kernel * probe.kernel;
    pd.set(0, 1);
    pd.set(1, probe.kernel);
    pd.set(2, probe.dilation);
    pd.set(3, probe.stride);
    pd.set(4, probe.kernel / 2);
    pd.set(6, count);
    if (cpu->load_param(pd) || gpu->load_param(pd) || !gpu->support_cuda || gpu->support_inplace)
        return 1;
    ncnn::Option opt = fp32_options();
    opt.cuda_device_index = index;
    opt.use_cuda = true;
    opt.use_fp16_storage = precision == Precision::fp16;
    opt.use_bf16_storage = precision == Precision::bf16;
    // A borrowed filter need not have trailing vector padding.
    std::vector<float> coefficients(count, 0.5f);
    ncnn::Mat weight(count, coefficients.data());
    ncnn::ModelBinFromMatArray host_model(&weight), device_model(&weight);
    ncnn::CudaTransfer transfer(device);
    if (cpu->load_model(host_model) || gpu->load_model(device_model))
        return 1;
    coefficients[0] = -1.f;
    if (gpu->upload_model(transfer, opt) || transfer.submit_and_wait())
        return 1;
    coefficients[0] = 0.5f;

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
        ncnn::Mat input(probe.width, 5, 3, 1);
        for (int j = 0; j < input.w * input.h * input.d; ++j)
            input[j] = ((j + 13 * i) % 31 - 15) / 8.f;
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
        if (commands[i]->submit_and_wait() || actual[i].elemsize != (precision == Precision::fp32 ? 4u : 2u))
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
    const char* symbol = "unavailable";
#if CUDART_VERSION >= 13000
    if (cudaFuncGetName(&symbol, entry) != cudaSuccess)
        return 1;
#endif
    std::printf("%s %s streams=%p,%p dispatch=%s entry=%p ", layer, precision_name(precision),
                (void*)streams[0], (void*)streams[1], algorithms[probe.algorithm], entry);
    std::printf("w=%d k=%d stride=%d dilation=%d", probe.width, probe.kernel, probe.stride, probe.dilation);
    std::printf(" CPU checks=2 kernel=%s\n", symbol);
    return 0;
}

static int check_streams(Precision precision)
{
    const Probe probes[] = {
        {13, 1, 1, 1, 0},
        {12, 1, 1, 1, 1},
        {12, 1, 2, 1, 0},
        {13, 3, 1, 1, 2},
        {13, 3, 2, 1, 3},
        {13, 3, 3, 1, 4},
        {13, 2, 2, 1, 4},
        {13, 2, 1, 1, 0},
        {13, 2, 2, 2, 0},
        {13, 3, 2, 2, 0},
    };
    void* entries[sizeof(algorithms) / sizeof(algorithms[0])] = {};
    for (const Probe& probe : probes)
    {
        if (check_probe(precision, probe, entries[probe.algorithm]))
            return 1;
    }
    // Repeated fallback probes must use the same entry, and all specialized
    // algorithms must resolve to distinct captured functions.
    for (void* entry : entries)
    {
        int hits = 0;
        for (void* other : entries)
            hits += entry == other;
        if (!entry || hits != 1)
            return 1;
    }
    return 0;
}

static int test_deconvolutiondepthwise3d(const ncnn::Mat& input, int outputs, int groups, int k, int stride, int pad,
                               int bias, int activation, int dilation = 1, bool asymmetric = false, int extra = 0, int requested = 0)
{
    const int kh = asymmetric ? 2 : k;
    const int kd = asymmetric ? 1 : k;
    const int count = outputs * (input.c / groups) * k * kh * kd;
    ncnn::ParamDict pd;
    pd.set(0, outputs);
    pd.set(1, k);
    pd.set(11, kh);
    pd.set(21, kd);
    pd.set(2, dilation);
    pd.set(3, stride);
    pd.set(4, pad);
    pd.set(5, bias);
    pd.set(6, count);
    pd.set(7, groups);
    pd.set(9, activation);
    ncnn::Mat params(2);
    params[0] = activation == 3 ? -0.375f : 0.125f;
    params[1] = 0.5f;
    pd.set(10, params);
    pd.set(18, extra);
    if (requested)
    {
        pd.set(25, requested);
        pd.set(26, requested - 1);
        pd.set(27, requested - 2);
    }
    if (asymmetric)
    {
        pd.set(12, 1);
        pd.set(22, 2);
        pd.set(13, 1);
        pd.set(23, 2);
        pd.set(15, 2);
        pd.set(14, 1);
        pd.set(16, 0);
        pd.set(24, 0);
        pd.set(17, 1);
        pd.set(19, 0);
        pd.set(20, 1);
    }

    auto model = make_linear_weights(count, outputs, groups);
    if (!bias)
        model.resize(1);
    return test_layer(layer, pd, model, input,
               "out=%d groups=%d kernel=%dx%dx%d stride=%d dilation=%d pad=%d asymmetric=%d extra=%d target=%d bias=%d act=%d",
               outputs, groups, k, kh, kd, stride, dilation, pad, (int)asymmetric, extra, requested, bias, activation);
}

int run()
{
    return 0
           || test_deconvolutiondepthwise3d(RandomMat(1, 1, 1, 1), 1, 1, 1, 1, 0, 0, 0)
           || test_deconvolutiondepthwise3d(RandomMat(7, 5, 3, 5), 5, 5, 3, 1, 1, 1, 1)
           || test_deconvolutiondepthwise3d(RandomMat(9, 7, 5, 6), 9, 3, 3, 2, 1, 0, 2, 2, true, 1)
           || test_deconvolutiondepthwise3d(RandomMat(8, 7, 5, 4), 8, 2, 2, 2, -233, 1, 3, 1, false, 1, 9)
           || test_deconvolutiondepthwise3d(RandomMat(6, 5, 4, 3), 3, 3, 3, 2, -234, 1, 4, 2, false, 0, 8)
           || test_deconvolutiondepthwise3d(RandomMat(5, 4, 3, 4), 7, 1, 1, 1, 0, 0, 5)
           || test_deconvolutiondepthwise3d(RandomMat(8, 6, 5, 4), 8, 2, 3, 2, 1, 1, 6, 1, false, 1)
           || test_deconvolutiondepthwise3d(RandomMat(13, 9, 4, 3), 6, 3, 3, 1, 1, 1, 0)
           || test_deconvolutiondepthwise3d(RandomMat(11, 8, 7, 4), 4, 4, 3, 1, 2, 0, 0, 2)
           || test_deconvolutiondepthwise3d(RandomMat(16, 12, 6, 8), 8, 8, 1, 1, 0, 1, 0)
           || test_deconvolutiondepthwise3d(RandomMat(9, 7, 5, 8), 8, 4, 3, 2, 1, 1, 0, 1, false, 1)
           || test_deconvolutiondepthwise3d(RandomMat(9, 8, 5, 6), 9, 3, 2, 2, 0, 1, 2, 1, false, 1)
           || test_deconvolutiondepthwise3d(RandomMat(17, 15, 7, 8), 8, 8, 3, 1, 1, 1, 1)
           || test_deconvolutiondepthwise3d(RandomMat(24, 24, 8, 16), 16, 4, 3, 2, 1, 1, 0, 1, false, 1)
           || test_deconvolutiondepthwise3d(RandomMat(11, 9, 5, 6), 9, 3, 3, 2, 1, 0, 2, 2, true, 1)
           || test_deconvolutiondepthwise3d(RandomMat(32, 24, 12, 16), 16, 16, 1, 1, 0, 1, 0)
           || test_deconvolutiondepthwise3d(RandomMat(18, 16, 8, 16), 16, 16, 2, 2, 0, 1, 0)
           || test_check("two-stream forward", check_streams);
}

} // namespace test_cuda_deconvolutiondepthwise3d
#endif // NCNN_CUDA
