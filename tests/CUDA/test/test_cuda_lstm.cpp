// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "case_pipeline.h"
#include "command.h"
#include "gpu.h"
#include <cmath>

namespace test_cuda_lstm {

using namespace cuda_test;

extern const char layer[] = "LSTM";

static ncnn::Mat matrix(int columns, int rows, bool quantized)
{
    ncnn::Mat values = RandomMat(columns * rows);
    const float factor = quantized ? 63.5f : 0.375f / std::sqrt((float)columns);
    for (int i = 0; i < values.w; i++)
        values[i] *= factor;
    return quantized ? encode(values, Precision::int8) : values;
}

static ncnn::Mat scales(int columns, int rows, int phase)
{
    ncnn::Mat values(rows);
    for (int i = 0; i < rows; i++)
        values[i] = (160 + (i * 13 + phase) % 71) * std::sqrt((float)columns);
    return values;
}

static std::vector<ncnn::Mat> model(ncnn::ParamDict& pd, int width, int outputs, int direction, int hidden, bool quantized)
{
    const int directions = direction == 2 ? 2 : 1;
    if (hidden)
        pd.set(3, hidden);
    else
        hidden = outputs;
    const int rows = 4 * hidden * directions;
    pd.set(0, outputs);
    pd.set(1, width * rows);
    pd.set(2, direction);
    pd.set(8, quantized ? 1 : 0);

    std::vector<ncnn::Mat> weights;
    weights.push_back(matrix(width, rows, quantized));
    weights.push_back(make_input(ncnn::Mat(rows), 0.125f, 0.f, 11));
    weights.push_back(matrix(outputs, rows, quantized));
    if (hidden != outputs)
        weights.push_back(matrix(hidden, outputs * directions, false));
    if (quantized)
    {
        weights.push_back(scales(width, rows, 3));
        weights.push_back(scales(outputs, rows, 47));
    }
    return weights;
}

struct StreamCase
{
    explicit StreamCase(const ncnn::CudaDevice* device) : cmd(device) {}

    ncnn::CudaCompute cmd;
    cudaStream_t stream = nullptr;
    ncnn::Option opt;
    std::vector<ncnn::CudaMat> inputs, outputs;
    std::vector<ncnn::Mat> encoded, expected, actual;
};

static bool captured_forward(ncnn::Layer& gpu, StreamCase& c, bool single, int expected_kernels)
{
    auto forward = [&]() {
        return single ? gpu.forward(c.inputs[0], c.outputs[0], c.cmd, c.opt)
                      : gpu.forward(c.inputs, c.outputs, c.cmd, c.opt);
    };
    if (forward() || c.cmd.submit_and_wait()) return false;
    if (cudaStreamBeginCapture(c.stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
    const int ret = forward();
    cudaGraph_t graph = nullptr;
    if (cudaStreamEndCapture(c.stream, &graph) != cudaSuccess || !graph) return false;
    size_t count = 0;
    bool ok = ret == 0 && cudaGraphGetNodes(graph, nullptr, &count) == cudaSuccess;
    std::vector<cudaGraphNode_t> nodes(count);
    ok = ok && cudaGraphGetNodes(graph, nodes.data(), &count) == cudaSuccess;
    int kernels = 0;
    for (auto node : nodes)
    {
        cudaGraphNodeType type{};
        if (cudaGraphNodeGetType(node, &type) != cudaSuccess) ok = false;
        if (type == cudaGraphNodeTypeKernel)
        {
            cudaKernelNodeParams params{};
            if (cudaGraphKernelNodeGetParams(node, &params) != cudaSuccess || params.gridDim.y != 2)
                ok = false;
            if (expected_kernels == 1 && (params.sharedMemBytes == 0 || params.gridDim.x != 1))
                ok = false;
            kernels++;
        }
    }
    return cudaGraphDestroy(graph) == cudaSuccess && ok && kernels == expected_kernels;
}

static int check_invalid_params(Precision)
{
    std::unique_ptr<ncnn::Layer> op(ncnn::create_layer_cuda(layer));
    if (!op) return 1;
    ncnn::ParamDict pd;
    pd.set(0, 5);
    pd.set(1, 60);
    pd.set(2, 3);
    if (op->load_param(pd) == 0 || op->support_cuda) return 1;
    pd.set(2, 0);
    pd.set(1, 7);
    if (op->load_param(pd) == 0 || op->support_cuda) return 1;
    pd.set(0, 0);
    if (op->load_param(pd) == 0 || op->support_cuda) return 1;
    pd.set(0, 5);
    pd.set(1, 60);
    pd.set(3, 0);
    if (op->load_param(pd) == 0 || op->support_cuda) return 1;
    return 0;
}

static int check_dispatch(Precision precision, int width, int outputs, int hidden, bool scan, bool packed = true)
{
    int index;
    if (cudaGetDevice(&index) != cudaSuccess) return 1;
    const auto* device = ncnn::get_gpu_device_cuda(index);
    const bool quantized = precision == Precision::int8;
    const Precision storage = quantized ? Precision::fp32 : precision;
    ncnn::ParamDict pd;
    auto weights = model(pd, width, outputs, 2, hidden, quantized);
    if (!quantized)
        for (auto& weight : weights)
            weight = decode(encode(weight, storage), storage);

    Pipeline cpu{std::unique_ptr<ncnn::Layer>(ncnn::create_layer_naive(layer)), fp32_options()};
    Pipeline gpu{std::unique_ptr<ncnn::Layer>(ncnn::create_layer_cuda(layer)), fp32_options()};
    if (!device || !device->is_valid() || !cpu.op || !gpu.op) return 1;
    cpu.opt.use_int8_inference = quantized;
    gpu.op->cudadev = device;
    gpu.opt.use_cuda = true;
    gpu.opt.cuda_device_index = index;
    gpu.opt.use_fp16_storage = precision == Precision::fp16;
    gpu.opt.use_bf16_storage = precision == Precision::bf16;
    gpu.opt.use_int8_inference = gpu.opt.use_int8_storage = quantized;
    gpu.opt.use_int8_arithmetic = packed && quantized;
    if (cpu.op->load_param(pd) || gpu.op->load_param(pd) || !gpu.op->support_cuda || gpu.op->support_inplace
        || !cpu.prepare(weights) || !gpu.prepare(weights)) return 1;
    ncnn::CudaTransfer transfer(device);
    if (gpu.op->upload_model(transfer, gpu.opt) || transfer.submit_and_wait()) return 1;

    const int steps = 5;
    const int expected_kernels = scan ? 1 : (quantized ? steps : 1) + steps + (hidden == outputs ? 0 : steps);
    StreamCase cases[] = {StreamCase(device), StreamCase(device)};
    for (auto& c : cases)
    {
        c.opt = gpu.opt;
        c.opt.blob_cudaallocator = c.opt.workspace_cudaallocator = c.cmd.blob_allocator();
        if (!c.opt.blob_cudaallocator || c.cmd.get_stream(c.stream) || !c.stream) return 1;
        std::vector<ncnn::Mat> host = {RandomMat(width, steps), RandomMat(outputs, 2), RandomMat(hidden, 2)};
        c.inputs.resize(host.size());
        for (size_t i = 0; i < host.size(); i++)
        {
            c.encoded.push_back(encode(host[i], storage));
            c.cmd.record_clone(c.encoded.back(), c.inputs[i], c.opt);
            if (c.inputs[i].empty()) return 1;
        }
        if (c.cmd.submit_and_wait()) return 1;
    }
    if (cases[0].stream == cases[1].stream || cases[0].inputs[0].gpu_data == cases[1].inputs[0].gpu_data) return 1;

    for (bool single : {true, false})
    {
        for (auto& c : cases)
        {
            const size_t count = single ? 1 : c.inputs.size();
            c.outputs.resize(count);
            c.actual.resize(count);
            c.expected.resize(count);
            std::vector<ncnn::Mat> host;
            for (const auto& input : c.encoded) host.push_back(decode(input, storage));
            const int ret = single ? cpu.op->forward(host[0], c.expected[0], cpu.opt)
                                   : cpu.op->forward(host, c.expected, cpu.opt);
            if (ret || !captured_forward(*gpu.op, c, single, expected_kernels)) return 1;
            for (auto& value : c.expected) value = encode(value, storage);
        }
        // Interleave the live submissions and downloads before either wait.
        for (auto& c : cases)
        {
            const int ret = single ? gpu.op->forward(c.inputs[0], c.outputs[0], c.cmd, c.opt)
                                   : gpu.op->forward(c.inputs, c.outputs, c.cmd, c.opt);
            if (ret) return 1;
        }
        for (auto& c : cases)
            for (size_t i = 0; i < c.outputs.size(); i++)
                c.cmd.record_clone(c.outputs[i], c.actual[i], c.opt);

        for (auto& c : cases)
        {
            if (c.cmd.submit_and_wait()) return 1;
            const LayerCase check{layer, precision, pd, weights, c.encoded, c.expected, {precision}};
            for (size_t i = 0; i < c.outputs.size(); i++)
                if (!matches(c.actual[i], c.expected[i], check)) return 1;
        }
    }
    return 0;
}

static int check_streams(Precision precision)
{
    // Capture both algorithms at the inclusive row and input-width limits,
    // then cross each limit separately. Exercise the scalar INT8 option too.
    return check_dispatch(precision, 16, 8, 12, true)
           || check_dispatch(precision, 256, 128, 128, true)
           || check_dispatch(precision, 256, 129, 128, false)
           || check_dispatch(precision, 257, 128, 128, false)
           || check_dispatch(precision, 32, 128, 129, false)
           || (precision == Precision::int8 && check_dispatch(precision, 128, 160, 160, false, false));
}

// Bit 0 supplies initial state. Bit 1 requests final state.
static int test_lstm(int width, int steps, int outputs, int direction, int states, int hidden = 0, bool boundaries = false, bool vector_state = false)
{
    ncnn::ParamDict pd;
    const bool quantized = current_precision() == Precision::int8;
    const auto weights = model(pd, width, outputs, direction, hidden, quantized);
    std::vector<ncnn::Mat> inputs = {RandomMat(width, steps)};
    if (states & 1)
    {
        const int directions = direction == 2 ? 2 : 1;
        inputs.push_back(RandomMat(outputs, directions));
        inputs.push_back(RandomMat(hidden ? hidden : outputs, directions));
    }
    if (vector_state)
    {
        for (size_t i = 1; i < inputs.size(); i++)
            inputs[i] = inputs[i].reshape(inputs[i].w);
        if (quantized) pd.set(8, 2);
    }
    if (boundaries)
    {
        // Exercise a zero row and exact halfway products at a dynamic scale of 1.
        inputs[0].row(0)[0] = 127.f;
        inputs[0].row(0)[1] = -127.f;
        inputs[0].row(0)[2] = 0.5f;
        inputs[0].row(0)[3] = -0.5f;
        for (int i = 0; i < width; i++)
            inputs[0].row(1)[i] = 0.f;
        inputs[1].fill(0.f);
    }
    return test_layer(layer, pd, weights, inputs, (states & 2) ? 3 : 1, "out=%d dir=%d states=%d hidden=%d boundaries=%d",
               outputs, direction, states, hidden ? hidden : outputs, (int)boundaries);
}

int run()
{
    return test_lstm(1, 1, 1, 0, 0)
           || test_lstm(1, 4, 2, 2, 3)
           || test_lstm(2, 2, 1, 1, 1)
           || test_lstm(3, 5, 7, 0, 2)
           || test_lstm(7, 11, 5, 1, 3)
           || test_lstm(16, 1, 8, 2, 2)
           || test_lstm(17, 8, 15, 2, 1)
           || test_lstm(19, 15, 8, 0, 0)
           || test_lstm(8, 16, 16, 2, 3)
           || test_lstm(31, 3, 31, 1, 0)
           || test_lstm(32, 7, 32, 2, 3)
           || test_lstm(63, 5, 65, 0, 3)
           || test_lstm(64, 1, 64, 0, 3)
           || test_lstm(80, 32, 128, 0, 0)
           || test_lstm(128, 16, 128, 2, 3)
           || test_lstm(256, 8, 256, 1, 3)
           || test_lstm(512, 4, 512, 0, 0)
           || test_lstm(17, 7, 13, 1, 1)
           || test_lstm(31, 15, 33, 2, 2)
           || test_lstm(2, 5, 17, 0, 3, 15)
           || test_lstm(2, 5, 79, 1, 1, 33)
           || test_lstm(19, 9, 7, 2, 3, 15)
           || test_lstm(1, 1, 1, 2, 2, 3)
           || test_lstm(37, 4, 33, 2, 0, 17)
           || test_lstm(128, 16, 64, 0, 3, 128)
           || test_lstm(256, 8, 128, 2, 0, 256)
           || test_lstm(9, 3, 11, 2, 3, 13, true)
           || test_lstm(13, 5, 9, 0, 3, 7, false, true)
           || test_check("invalid model parameters", check_invalid_params)
           || test_check("two streams, scan and parallel dispatch boundaries", check_streams);
}

} // namespace test_cuda_lstm
#endif // NCNN_CUDA
