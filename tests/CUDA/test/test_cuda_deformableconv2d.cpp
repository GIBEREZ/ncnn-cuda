// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "command.h"
#include "gpu.h"
#include "modelbin.h"

#include <cstdio>
#include <memory>

namespace test_cuda_deformableconv2d {

using namespace cuda_test;

extern const char layer[] = "DeformableConv2D";

struct Probe
{
    int width, height, outputs;
    int algorithm;
};

static const char* const algorithms[] = {"single", "tile2", "tile4"};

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
    const int count = probe.outputs;
    pd.set(0, probe.outputs);
    pd.set(1, 1);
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
    std::vector<ncnn::CudaMat> inputs[2], outputs[2];
    for (int i = 0; i < 2; ++i)
    {
        auto& cmd = *commands[i];
        if (cmd.get_stream(streams[i]) || !streams[i] || streams[i] == cudaStreamLegacy || streams[i] == cudaStreamPerThread)
            return 1;
        opt.blob_cudaallocator = opt.workspace_cudaallocator = cmd.blob_allocator();
        if (!opt.blob_cudaallocator)
            return 1;
        ncnn::Mat input(probe.width, probe.height, 1);
        for (int j = 0; j < input.w * input.h * input.d; ++j)
            input[j] = ((j + 13 * i) % 31 - 15) / 8.f;
        ncnn::Mat offsets(input.w, input.h, 2);
        offsets.fill(0.f);
        std::vector<ncnn::Mat> cpu_outputs(1);
        if (cpu->forward({input, offsets}, cpu_outputs, fp32_options()))
            return 1;
        reference[i] = cpu_outputs[0];
        inputs[i].resize(2);
        outputs[i].resize(1);
        cmd.record_clone(encode(input, precision), inputs[i][0], opt);
        cmd.record_clone(encode(offsets, precision), inputs[i][1], opt);
        reference[i] = encode(reference[i], precision);
        outputs[i][0].create_like(reference[i], opt.blob_cudaallocator);
        if (outputs[i][0].empty() || cmd.submit_and_wait())
            return 1;
    }
    if (streams[0] == streams[1] || inputs[0][0].gpu_data == inputs[1][0].gpu_data)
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
    std::printf("w=%d h=%d outputs=%d", probe.width, probe.height, probe.outputs);
    std::printf(" CPU checks=2 kernel=%s\n", symbol);
    return 0;
}

static int check_streams(Precision precision)
{
    const Probe probes[] = {
        {17, 5, 1, 0},
        {255, 8, 16, 0},
        {256, 8, 16, 1},
        {511, 8, 16, 1},
        {512, 8, 16, 2},
        {512, 8, 17, 0},
        {512, 8, 18, 1},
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

static int test_deformableconv2d(const ncnn::Mat& input, int outputs, int kw, int kh, int stride, int dilation,
                                   int left, int right, int top, int bottom, int bias, int activation, bool mask, bool boundary = false)
{
    const int taps = kw * kh;
    const int outw = (input.w + left + right - 1 - (kw - 1) * dilation) / stride + 1;
    const int outh = (input.h + top + bottom - kh) / stride + 1;
    const int count = outputs * input.c * taps;
    ncnn::ParamDict pd;
    pd.set(0, outputs);
    pd.set(1, kw);
    pd.set(11, kh);
    pd.set(2, dilation);
    pd.set(12, 1);
    pd.set(3, stride);
    pd.set(4, left);
    pd.set(15, right);
    pd.set(14, top);
    pd.set(16, bottom);
    pd.set(5, bias);
    pd.set(6, count);
    pd.set(9, activation);
    ncnn::Mat params(2);
    params[0] = activation == 3 ? -0.25f : 0.125f;
    params[1] = 0.5f;
    pd.set(10, params);

    auto model = make_linear_weights(count, outputs, outputs);
    if (!bias)
        model.resize(1);
    ncnn::Mat offsets = RandomMat(outw, outh, 2 * taps);
    if (boundary)
    {
        const float delta[] = {-1.f, -0.75f, 0.f, 0.25f, 1.f, 1.5f};
        for (int q = 0; q < offsets.c; ++q)
        {
            float* data = offsets.channel(q);
            for (int i = 0; i < outw * outh; ++i)
                data[i] = delta[(i + q) % 6];
        }
    }
    std::vector<ncnn::Mat> inputs = {input, offsets};
    if (mask)
        inputs.push_back(RandomMat(outw, outh, taps));
    return test_layer(layer, pd, model, inputs, 1,
               "out=%d kernel=%dx%d stride=%d dilation=%dx1 pad=%d,%d,%d,%d bias=%d act=%d mask=%d boundary=%d",
               outputs, kw, kh, stride, dilation, left, right, top, bottom, bias, activation, (int)mask, (int)boundary);
}

int run()
{
    return 0
           || test_deformableconv2d(RandomMat(1, 1, 1), 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, false, true)
           || test_deformableconv2d(RandomMat(7, 5, 3), 5, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, true)
           || test_deformableconv2d(RandomMat(8, 6, 4), 3, 3, 2, 2, 2, 2, 1, 1, 0, 0, 2, false)
           || test_deformableconv2d(RandomMat(13, 9, 4), 8, 3, 3, 2, 1, 1, 1, 1, 1, 1, 3, true, true)
           || test_deformableconv2d(RandomMat(17, 11, 4), 7, 1, 1, 1, 1, 0, 0, 0, 0, 0, 4, false, true)
           || test_deformableconv2d(RandomMat(5, 9, 2), 4, 2, 3, 1, 1, 0, 1, 2, 0, 1, 5, false)
           || test_deformableconv2d(RandomMat(9, 7, 3), 6, 3, 2, 1, 2, 2, 2, 0, 1, 1, 6, true)
           || test_deformableconv2d(RandomMat(16, 16, 8), 16, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, true)
           || test_deformableconv2d(RandomMat(21, 15, 8), 12, 3, 3, 2, 1, 1, 1, 1, 1, 0, 0, false)
           || test_deformableconv2d(RandomMat(19, 13, 4), 8, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, false)
           || test_deformableconv2d(RandomMat(64, 48, 8), 16, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, false)
           || test_deformableconv2d(RandomMat(65, 64, 3), 16, 1, 1, 1, 1, 0, 0, 0, 0, 1, 2, true, true)
           || test_deformableconv2d(RandomMat(32, 32, 16), 16, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, true)
           || test_deformableconv2d(RandomMat(43, 31, 8), 12, 3, 3, 2, 1, 1, 1, 1, 1, 0, 0, false)
           || test_deformableconv2d(RandomMat(19, 17, 6), 7, 3, 2, 1, 2, 2, 1, 1, 0, 1, 2, true)
           || test_deformableconv2d(RandomMat(64, 48, 16), 32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, true)
           || test_check("two-stream forward", check_streams);
}

} // namespace test_cuda_deformableconv2d
#endif // NCNN_CUDA
