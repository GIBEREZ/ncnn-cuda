// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "case_pipeline.h"
#include "command.h"
#include "gpu.h"

#include <cstdio>
#include <cstring>
#include <memory>

namespace test_cuda_memorydata {

using namespace cuda_test;

extern const char layer[] = "MemoryData";

static int test_cuda_memorydata(int width, int height, int channels)
{
    const bool bytes = current_precision() == Precision::int8;
    ncnn::ParamDict pd;
    pd.set(0, width);
    pd.set(1, height);
    pd.set(2, channels);
    pd.set(21, bytes ? 3 : 1);
    ncnn::Mat data = make_input(ncnn::Mat(width, height, channels), 64.f);
    if (bytes) data = encode(data, Precision::int8);
    return test_layer(layer, pd, {data}, std::vector<ncnn::Mat>(), 1, "model=%dx%dx%d", width, height, channels);
}

static int test_cuda_memorydata_model()
{
    return 0
           || test_cuda_memorydata(1, 1, 1)
           || test_cuda_memorydata(7, 3, 5)
           || test_cuda_memorydata(16, 8, 4);
}

static int test_cuda_memorydata_shape(ncnn::Mat shape, int load_type)
{
    const bool bytes = current_precision() == Precision::int8;
    ncnn::ParamDict pd;
    pd.set(0, shape.w);
    if (shape.dims >= 2) pd.set(1, shape.h);
    if (shape.dims >= 3) pd.set(2, shape.c);
    if (shape.dims == 4) pd.set(11, shape.d);
    pd.set(21, load_type);
    ncnn::Mat data = make_input(shape, 64.f);
    if (bytes)
    {
        data = encode(data, Precision::int8);
        if (data.empty()) return 1;
        for (int q = 0; q < data.c; ++q)
        {
            signed char* values = data.channel(q);
            values[0] = -128;
            values[data.w * data.h * data.d - 1] = 127;
        }
    }
    return test_layer(layer, pd, {data}, std::vector<ncnn::Mat>(), 1,
                      "model=%dx%dx%dx%d dims=%d load_type=%d", shape.w, shape.h, shape.d, shape.c, shape.dims, load_type);
}

struct CopyRun
{
    explicit CopyRun(const ncnn::CudaDevice* device)
        : cmd(device), gpu{std::unique_ptr<ncnn::Layer>(ncnn::create_layer_cuda(layer)), fp32_options()}, outputs(1)
    {
    }

    ncnn::CudaCompute cmd;
    cudaStream_t stream = nullptr;
    Pipeline gpu;
    std::vector<ncnn::CudaMat> outputs;
    ncnn::CudaMat held;
    ncnn::Mat expected, first, changed, fresh;
};

// The preallocated forward must enqueue exactly one copy on its own stream.
static bool capture_copy(CopyRun& run)
{
    if (cudaStreamBeginCapture(run.stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
    const int ret = run.gpu.op->forward({}, run.outputs, run.cmd, run.gpu.opt);
    cudaGraph_t graph = nullptr;
    const cudaError_t end = cudaStreamEndCapture(run.stream, &graph);
    cudaGraphNode_t node = nullptr;
    cudaGraphNodeType type{};
    size_t count = 0;
    const bool ok = !ret && end == cudaSuccess && graph &&
                    cudaGraphGetNodes(graph, nullptr, &count) == cudaSuccess && count == 1 &&
                    cudaGraphGetNodes(graph, &node, &count) == cudaSuccess &&
                    cudaGraphNodeGetType(node, &type) == cudaSuccess &&
                    (type == cudaGraphNodeTypeKernel || type == cudaGraphNodeTypeMemcpy);
    if (graph && cudaGraphDestroy(graph) != cudaSuccess) return false;
    if (ok)
        std::printf("MemoryData stream=%p bytes=%zu captured=%s\n", (void*)run.stream, run.outputs[0].alloc_bytes,
                    type == cudaGraphNodeTypeKernel ? "kernel" : "memcpy");
    return ok;
}

// The model owns the source. Only the fixed output belongs to the recorded graph.
static int check_graph_replay(CopyRun (&runs)[2], Precision precision)
{
    for (CopyRun& run : runs)
    {
        ncnn::CudaMat& output = run.outputs[0];
        const void* address = output.gpu_data;
        const ncnn::CudaMat* bindings[] = {&output};
        const int ret = run.cmd.record_graph(bindings, 1, [&](cudaStream_t stream) {
            if (stream != run.stream) return -1;
            return run.gpu.op->forward({}, run.outputs, run.cmd, run.gpu.opt);
        });
        if (ret || output.gpu_data != address || run.cmd.replay_graph()) return 1;
        run.cmd.record_clone(output, run.first, run.gpu.opt);
    }
    for (CopyRun& run : runs)
    {
        ncnn::CudaMat& output = run.outputs[0];
        if (cudaMemsetAsync(output.gpu_data, 0, output.alloc_bytes, run.stream) != cudaSuccess || run.cmd.replay_graph())
            return 1;
        run.cmd.record_clone(output, run.fresh, run.gpu.opt);
    }
    for (CopyRun& run : runs)
    {
        const LayerCase comparison{layer, precision, {}, {}, {}, {run.expected}, {precision}};
        if (run.cmd.reset() || !matches(run.first, run.expected, comparison) || !matches(run.fresh, run.expected, comparison))
            return 1;
    }
    return 0;
}

static int check_copy_boundary(Precision precision, int boundary)
{
    int index;
    if (cudaGetDevice(&index) != cudaSuccess) return 1;
    const ncnn::CudaDevice* device = ncnn::get_gpu_device_cuda(index);
    if (!device || !device->is_valid()) return 1;

    const bool bytes = precision == Precision::int8;
    const int size = bytes ? 1 : precision == Precision::fp32 ? 4 : 2;
    CopyRun runs[] = {CopyRun(device), CopyRun(device)};
    for (int j = 0; j < 2; ++j)
    {
        CopyRun& run = runs[j];
        const int width = boundary / size + j;
        ncnn::Mat model;
        if (bytes)
        {
            // Include all signed byte values, without a float-to-INT8 round trip.
            model.create(width, (size_t)1);
            if (model.empty()) return 1;
            signed char* values = model;
            for (int i = 0; i < width; ++i)
                values[i] = (signed char)(((i + j * 11) & 255) - 128);
        }
        else model = make_input(ncnn::Mat(width), 1.f, 0.f, j * 11);
        ncnn::ParamDict pd;
        pd.set(0, width);
        pd.set(21, bytes ? 3 : 1);
        Pipeline cpu{std::unique_ptr<ncnn::Layer>(ncnn::create_layer_cpu(layer)), fp32_options()};
        std::vector<ncnn::Mat> reference(1);
        if (!cpu.op || cpu.op->load_param(pd) || !cpu.prepare({model}) || cpu.op->forward({}, reference, cpu.opt))
            return 1;
        run.expected = bytes ? reference[0] : encode(reference[0], precision);
        if (run.expected.empty() || run.expected.elemsize != (size_t)size || !run.gpu.op ||
            run.cmd.get_stream(run.stream) || !run.stream || !run.cmd.blob_allocator())
            return 1;
        run.gpu.op->cudadev = device;
        ncnn::Option& opt = run.gpu.opt;
        opt.use_cuda = true;
        opt.cuda_device_index = index;
        opt.use_fp16_storage = precision == Precision::fp16;
        opt.use_bf16_storage = precision == Precision::bf16;
        opt.use_int8_storage = opt.use_int8_inference = bytes;
        ncnn::CudaTransfer transfer(device);
        if (run.gpu.op->load_param(pd) || !run.gpu.op->support_cuda || !run.gpu.prepare({model}) ||
            run.gpu.op->upload_model(transfer, opt) || transfer.submit_and_wait())
            return 1;
        opt.blob_cudaallocator = opt.workspace_cudaallocator = run.cmd.blob_allocator();
        run.outputs[0].create_like(run.expected, opt.blob_cudaallocator);
        if (run.outputs[0].empty() || run.outputs[0].alloc_bytes != (size_t)(boundary + j * 16) || !capture_copy(run))
            return 1;
    }
    if (runs[0].stream == runs[1].stream || runs[0].outputs[0].gpu_data == runs[1].outputs[0].gpu_data)
        return 1;
    if (check_graph_replay(runs, precision))
        return 1;

    // Interleave the two commands. Hold and mutate the first output of each
    // while asking the same layer for another independent model copy.
    for (CopyRun& run : runs)
    {
        if (run.gpu.op->forward({}, run.outputs, run.cmd, run.gpu.opt)) return 1;
        run.held = run.outputs[0];
        run.cmd.record_clone(run.held, run.first, run.gpu.opt);
        if (cudaMemsetAsync(run.held.gpu_data, 0, size, run.stream) != cudaSuccess) return 1;
    }
    for (CopyRun& run : runs)
    {
        if (run.gpu.op->forward({}, run.outputs, run.cmd, run.gpu.opt) || run.outputs[0].gpu_data == run.held.gpu_data)
            return 1;
        run.cmd.record_clone(run.held, run.changed, run.gpu.opt);
        run.cmd.record_clone(run.outputs[0], run.fresh, run.gpu.opt);
    }
    for (CopyRun& run : runs)
    {
        const LayerCase comparison{layer, precision, {}, {}, {}, {run.expected}, {precision}};
        if (run.cmd.submit_and_wait() || !matches(run.first, run.expected, comparison) || !matches(run.fresh, run.expected, comparison))
            return 1;
        std::memset(run.expected.data, 0, size);
        if (!matches(run.changed, run.expected, comparison)) return 1;
    }
    return 0;
}

static int check_memorydata_copies(Precision precision)
{
    return check_copy_boundary(precision, 64 * 1024) || check_copy_boundary(precision, 67200)
           || check_copy_boundary(precision, 1024 * 1024);
}

static int check_int8_storage(Precision)
{
    std::unique_ptr<ncnn::Layer> gpu(ncnn::create_layer_cuda(layer));
    if (!gpu || !gpu->support_int8_storage)
    {
        std::fprintf(stderr, "MemoryData CUDA layer does not advertise INT8 storage\n");
        return 1;
    }
    return 0;
}

int run()
{
    const bool bytes = current_precision() == Precision::int8;
    return test_cuda_memorydata_model()
           || test_cuda_memorydata_shape(ncnn::Mat(127), 0)
           || test_cuda_memorydata_shape(ncnn::Mat(7, 15), bytes ? 4 : 1)
           || test_cuda_memorydata_shape(ncnn::Mat(5, 3, 2, 7), bytes ? 6 : 1)
           || test_cuda_memorydata_shape(ncnn::Mat(56, 56, 64), bytes ? 8 : 1)
           || test_check("two streams and independent model copies", check_memorydata_copies)
           || (bytes && test_check("advertised INT8 storage", check_int8_storage));
}

} // namespace test_cuda_memorydata
#endif // NCNN_CUDA
