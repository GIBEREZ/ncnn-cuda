// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "command.h"
#include "gpu.h"
#include "modelbin.h"

#include <cstdio>
#include <memory>

namespace test_cuda_deconvolutiondepthwise1d {

using namespace cuda_test;

extern const char layer[] = "DeconvolutionDepthWise1D";

struct Probe
{
    int width, kernel, stride, dilation;
    int algorithm;
    int inputs = 1, outputs = 1;
    bool dynamic = false;
    int extra = 0;
};

static const char* const algorithms[] = {"general", "depthwise", "pair", "grouped", "grouped2"};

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
    const int count = probe.kernel * probe.inputs * probe.outputs;
    pd.set(0, probe.dynamic ? 0 : probe.outputs);
    pd.set(1, probe.dynamic ? 0 : probe.kernel);
    pd.set(2, probe.dilation);
    pd.set(3, probe.stride);
    pd.set(4, probe.kernel / 2);
    pd.set(6, probe.dynamic ? 0 : count);
    pd.set(7, 1);
    pd.set(18, probe.extra);
    pd.set(28, (int)probe.dynamic);
    if (cpu->load_param(pd) || gpu->load_param(pd) || !gpu->support_cuda || gpu->support_inplace)
        return 1;
    ncnn::Option opt = fp32_options();
    opt.cuda_device_index = index;
    opt.use_cuda = true;
    opt.use_fp16_storage = precision == Precision::fp16;
    opt.use_bf16_storage = precision == Precision::bf16;
    std::vector<float> coefficients(count, 0.5f);
    if (!probe.dynamic)
    {
        // A borrowed filter need not have trailing vector padding.
        ncnn::Mat weight(count, coefficients.data());
        ncnn::ModelBinFromMatArray host_model(&weight), device_model(&weight);
        ncnn::CudaTransfer transfer(device);
        if (cpu->load_model(host_model) || gpu->load_model(device_model))
            return 1;
        coefficients[0] = -1.f;
        if (gpu->upload_model(transfer, opt) || transfer.submit_and_wait())
            return 1;
        coefficients[0] = 0.5f;
    }

    ncnn::CudaCompute first(device), second(device);
    ncnn::CudaCompute* commands[] = {&first, &second};
    cudaStream_t streams[2] = {};
    ncnn::Mat reference[2], actual[2];
    std::vector<ncnn::CudaMat> inputs[2], outputs[2];
    const auto submit = [&](int i) {
        if (probe.dynamic)
            return gpu->forward(inputs[i], outputs[i], *commands[i], opt);
        return gpu->forward(inputs[i][0], outputs[i][0], *commands[i], opt);
    };
    for (int i = 0; i < 2; ++i)
    {
        auto& cmd = *commands[i];
        if (cmd.get_stream(streams[i]) || !streams[i] || streams[i] == cudaStreamLegacy || streams[i] == cudaStreamPerThread)
            return 1;
        opt.blob_cudaallocator = opt.workspace_cudaallocator = cmd.blob_allocator();
        if (!opt.blob_cudaallocator)
            return 1;
        ncnn::Mat input(probe.width, probe.inputs);
        for (int j = 0; j < input.w * input.h * input.d; ++j)
            input[j] = ((j + 13 * i) % 31 - 15) / 8.f;
        inputs[i].resize(probe.dynamic ? 2 : 1);
        outputs[i].resize(1);
        if (probe.dynamic)
        {
            ncnn::Mat filter(probe.kernel, probe.outputs, probe.inputs);
            filter.fill(i == 0 ? 0.5f : -0.25f);
            std::vector<ncnn::Mat> data = {input, filter};
            std::vector<ncnn::Mat> result(1);
            if (cpu->forward(data, result, fp32_options()))
                return 1;
            reference[i] = result[0];
            cmd.record_clone(encode(filter, precision), inputs[i][1], opt);
        }
        else if (cpu->forward(input, reference[i], fp32_options()))
            return 1;
        cmd.record_clone(encode(input, precision), inputs[i][0], opt);
        reference[i] = encode(reference[i], precision);
        outputs[i][0].create_like(reference[i], opt.blob_cudaallocator);
        if (outputs[i][0].empty() || cmd.submit_and_wait())
            return 1;
    }
    if (streams[0] == streams[1] || inputs[0][0].gpu_data == inputs[1][0].gpu_data
        || (probe.dynamic && inputs[0][1].gpu_data == inputs[1][1].gpu_data))
        return 1;

    for (int i = 0; i < 2; ++i)
    {
        auto& cmd = *commands[i];
        opt.blob_cudaallocator = opt.workspace_cudaallocator = cmd.blob_allocator();
        if (cudaStreamBeginCapture(streams[i], cudaStreamCaptureModeThreadLocal) != cudaSuccess)
            return 1;
        const int ret = submit(i);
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
        if (submit(i))
            return 1;
        cmd.record_clone(outputs[i][0], actual[i], opt);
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
    std::printf("w=%d k=%d stride=%d dilation=%d in=%d out=%d dynamic=%d extra=%d", probe.width, probe.kernel, probe.stride,
                probe.dilation, probe.inputs, probe.outputs, (int)probe.dynamic, probe.extra);
    std::printf(" CPU checks=2 kernel=%s\n", symbol);
    return 0;
}

static int check_streams(Precision precision)
{
    const Probe probes[] = {
        {137, 1, 1, 1, 1},
        {137, 3, 1, 1, 1},
        {137, 3, 2, 1, 1},
        {137, 3, 3, 1, 1},
        {137, 3, 2, 2, 1},
        {31, 1, 1, 1, 0},
        {32, 1, 1, 1, 1},
        {31, 3, 2, 1, 1, 1, 1, true, 1},
        {32, 3, 2, 1, 2, 1, 1, true, 1},
        {33, 3, 2, 1, 1, 1, 1, true},
        {2049, 3, 2, 1, 2, 1, 1, true, 1},
        {137, 3, 2, 1, 2, 1, 1, false, 1},
        {137, 5, 2, 1, 1, 1, 1, true, 1},
        {79, 3, 2, 1, 3, 3, 4, true},
        {79, 3, 2, 1, 3, 4, 3},
        {79, 3, 2, 1, 4, 4, 4},
        {79, 3, 2, 2, 4, 4, 4, true},
        {127, 7, 3, 2, 4, 5, 2, true},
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

static int test_deconvolutiondepthwise1d(const ncnn::Mat& input, int outputs, int groups, int k, int stride, int pad,
                                        int bias, int activation, bool dynamic, int dilation = 1, int extra = 0, int target = 0, bool volume_weights = false)
{
    const int count = outputs * (input.h / groups) * k;
    ncnn::ParamDict pd;
    pd.set(0, dynamic ? 0 : outputs);
    pd.set(1, dynamic ? 0 : k);
    pd.set(2, dilation);
    pd.set(3, stride);
    pd.set(4, pad);
    if (pad > 1)
        pd.set(15, pad - 1);
    pd.set(5, bias);
    pd.set(6, dynamic ? 0 : count);
    pd.set(7, groups);
    pd.set(9, activation);
    ncnn::Mat params(2);
    params[0] = activation == 3 ? -0.375f : 0.125f;
    params[1] = 0.5f;
    pd.set(10, params);
    pd.set(18, extra);
    pd.set(20, target);
    pd.set(28, (int)dynamic);

    if (dynamic)
    {
        const ncnn::Mat filter = volume_weights ? RandomMat(k, outputs / groups, 2, input.h / 2)
                                                : RandomMat(k, outputs / groups, input.h);
        std::vector<ncnn::Mat> inputs = {input, filter};
        if (bias)
            inputs.push_back(volume_weights ? RandomMat(outputs / groups, 1, groups) : RandomMat(outputs));
        return test_layer(layer, pd, {}, inputs, 1, "dynamic groups=%d stride=%d dilation=%d pad=%d extra=%d target=%d act=%d",
                   groups, stride, dilation, pad, extra, target, activation);
    }

    auto model = make_linear_weights(count, outputs, groups);
    if (!bias)
        model.resize(1);
    return test_layer(layer, pd, model, input, "out=%d groups=%d k=%d stride=%d dilation=%d pad=%d extra=%d target=%d bias=%d act=%d",
               outputs, groups, k, stride, dilation, pad, extra, target, bias, activation);
}

int run()
{
    return 0
           || test_deconvolutiondepthwise1d(RandomMat(1, 1), 1, 1, 1, 1, 0, 0, 0, false)
           || test_deconvolutiondepthwise1d(RandomMat(17, 5), 5, 5, 3, 1, 1, 1, 1, false)
           || test_deconvolutiondepthwise1d(RandomMat(33, 6), 9, 3, 5, 2, 2, 1, 2, true, 2, 1)
           || test_deconvolutiondepthwise1d(RandomMat(7, 4), 8, 2, 4, 2, -233, 0, 3, false, 1, 1, 10)
           || test_deconvolutiondepthwise1d(RandomMat(11, 4), 4, 4, 3, 2, -234, 0, 4, true, 1, 1, 21)
           || test_deconvolutiondepthwise1d(RandomMat(13, 4), 7, 1, 2, 3, 0, 1, 5, true, 1, 2)
           || test_deconvolutiondepthwise1d(RandomMat(5, 8), 12, 4, 3, 1, 2, 1, 6, false, 2)
           || test_deconvolutiondepthwise1d(RandomMat(17, 3), 3, 3, 3, 2, 1, 1, 0, true, 1, 1)
           || test_deconvolutiondepthwise1d(RandomMat(65, 8), 8, 2, 4, 2, 1, 1, 0, false, 1, 1)
           || test_deconvolutiondepthwise1d(RandomMat(137, 4), 4, 4, 3, 2, -233, 0, 0, true, 1, 1, 274)
           || test_deconvolutiondepthwise1d(RandomMat(19, 6), 9, 3, 3, 2, 1, 1, 0, true, 1, 0, 0, true)
           || test_deconvolutiondepthwise1d(RandomMat(2049, 32), 32, 32, 3, 2, -233, 0, 0, true, 1, 1, 4098)
           || test_deconvolutiondepthwise1d(RandomMat(129, 5), 5, 5, 3, 2, -234, 1, 2, true, 1, 1, 256)
           || test_deconvolutiondepthwise1d(RandomMat(128, 4), 4, 4, 3, 2, 0, 0, 4, false, 1, 1)
           || test_deconvolutiondepthwise1d(RandomMat(128, 4), 4, 4, 3, 2, 0, 1, 3, true, 1, 2)
           || test_deconvolutiondepthwise1d(RandomMat(97, 5), 5, 5, 5, 2, 2, 1, 5, true, 1, 3)
           || test_deconvolutiondepthwise1d(RandomMat(61, 3), 3, 3, 15, 1, 7, 0, 0, false)
           || test_deconvolutiondepthwise1d(RandomMat(137, 5), 5, 5, 9, 4, 2, 1, 2, true, 3, 2)
           || test_deconvolutiondepthwise1d(RandomMat(137, 6), 6, 6, 9, 6, 3, 1, 2, true, 4, 5)
           || test_deconvolutiondepthwise1d(RandomMat(131, 32), 24, 2, 8, 2, 3, 1, 1, false)
           || test_deconvolutiondepthwise1d(RandomMat(257, 24), 32, 2, 5, 1, 2, 1, 2, true)
           || test_deconvolutiondepthwise1d(RandomMat(67, 9), 15, 3, 7, 3, 2, 1, 0, true, 2)
           || test_deconvolutiondepthwise1d(RandomMat(191, 6), 12, 2, 4, 2, 1, 1, 3, true)
           || test_deconvolutiondepthwise1d(RandomMat(137, 16), 24, 4, 6, 2, 1, 1, 6, false, 2, 3)
           || test_deconvolutiondepthwise1d(RandomMat(17, 64), 128, 16, 5, 1, 2, 1, 1, false)
           || test_deconvolutiondepthwise1d(RandomMat(31, 5), 5, 5, 1, 1, 0, 0, 0, true)
           || test_deconvolutiondepthwise1d(RandomMat(32, 5), 5, 5, 1, 1, 0, 1, 3, true)
           || test_check("two-stream forward", check_streams);
}

} // namespace test_cuda_deconvolutiondepthwise1d
#endif // NCNN_CUDA
