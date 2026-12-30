// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "stream_check.h"

#if NCNN_CUDA
#include "backend.h"
#include "command.h"
#include "gpu.h"
#include "layer.h"

#include <cstdio>
#include <memory>

namespace cuda_test {
namespace {

struct StreamRun
{
    explicit StreamRun(const ncnn::CudaDevice* device) : cmd(device) {}

    ncnn::CudaCompute cmd;
    cudaStream_t stream = nullptr;
    ncnn::Option opt = fp32_options();
    ncnn::CudaMat input, output;
    ncnn::Mat reference, actual[2];
};

// Capture only the preallocated ReLU call. A kernel sent to a different
// stream would leave the graph empty. Run the uncaptured call separately.
static bool check_submission(ncnn::Layer& op, StreamRun& run, bool inplace)
{
    const auto submit = [&]() {
        return inplace ? op.forward_inplace(run.input, run.cmd, run.opt)
                       : op.forward(run.input, run.output, run.cmd, run.opt);
    };

    cudaGraph_t graph = nullptr;
    cudaError_t status = cudaStreamBeginCapture(run.stream, cudaStreamCaptureModeThreadLocal);
    if (status != cudaSuccess)
    {
        std::fprintf(stderr, "ReLU begin capture failed: %s\n", cudaGetErrorString(status));
        return false;
    }
    const int ret = submit();
    status = cudaStreamEndCapture(run.stream, &graph);
    size_t count = 0;
    cudaGraphNode_t node = nullptr;
    cudaGraphNodeType type{};
    const bool valid = ret == 0 && status == cudaSuccess && graph &&
                       cudaGraphGetNodes(graph, nullptr, &count) == cudaSuccess && count == 1 &&
                       cudaGraphGetNodes(graph, &node, &count) == cudaSuccess &&
                       cudaGraphNodeGetType(node, &type) == cudaSuccess && type == cudaGraphNodeTypeKernel;
    if (graph && cudaGraphDestroy(graph) != cudaSuccess)
        return false;
    if (!valid)
    {
        std::fprintf(stderr, "ReLU %s capture failed on %p: ret=%d end=%s nodes=%zu\n",
                     inplace ? "inplace" : "forward", (void*)run.stream, ret, cudaGetErrorString(status), count);
        return false;
    }
    return submit() == 0;
}

} // namespace

int check_relu_streams(Precision precision)
{
    int index;
    if (cudaGetDevice(&index) != cudaSuccess)
        return 1;
    const ncnn::CudaDevice* device = ncnn::get_gpu_device_cuda(index);
    std::unique_ptr<ncnn::Layer> cpu(ncnn::create_layer_naive("ReLU"));
    std::unique_ptr<ncnn::Layer> gpu(ncnn::create_layer_cuda("ReLU"));
    if (!device || !device->is_valid() || !cpu || !gpu)
        return 1;

    // Test ordinary ReLU on signed bytes and exactly representable leaky products on floating inputs.
    ncnn::ParamDict pd;
    pd.set(0, precision == Precision::int8 ? 0.f : 0.125f);
    gpu->cudadev = device;
    if (cpu->load_param(pd) || gpu->load_param(pd) || !gpu->support_cuda || !gpu->support_inplace)
        return 1;

    StreamRun runs[] = {StreamRun(device), StreamRun(device)};
    for (int i = 0; i < 2; ++i)
    {
        StreamRun& r = runs[i];
        if (r.cmd.get_stream(r.stream) || !r.stream || r.stream == cudaStreamLegacy || r.stream == cudaStreamPerThread)
            return 1;
        r.opt.use_cuda = true;
        r.opt.cuda_device_index = index;
        r.opt.use_fp16_storage = precision == Precision::fp16;
        r.opt.use_bf16_storage = precision == Precision::bf16;
        r.opt.use_int8_storage = r.opt.use_int8_inference = precision == Precision::int8;
        r.opt.blob_cudaallocator = r.opt.workspace_cudaallocator = r.cmd.blob_allocator();
        r.reference.create(257);
        if (!r.opt.blob_cudaallocator || r.reference.empty())
            return 1;
        for (int j = 0; j < r.reference.w; ++j)
            r.reference[j] = precision == Precision::int8 ? (float)((j * 7 + i * 11) % 255 - 127) : ((j * 7 + i * 11) % 63 - 31) / 16.f;

        const ncnn::Mat input = encode(r.reference, precision);
        if (input.empty() || input.elemsize != (precision == Precision::fp32 ? 4u : precision == Precision::int8 ? 1u : 2u))
            return 1;
        r.cmd.record_clone(input, r.input, r.opt);
        if (r.input.empty() || cpu->forward_inplace(r.reference, fp32_options()) != 0)
            return 1;
        r.output.create_like(r.input, r.opt.blob_cudaallocator);
        if (r.output.empty() || r.output.gpu_data == r.input.gpu_data)
            return 1;
    }
    if (runs[0].stream == runs[1].stream || runs[0].input.gpu_data == runs[1].input.gpu_data)
        return 1;

    // Alternate A/B for each path. Queue both downloads before waiting on either stream.
    for (int path = 0; path < 2; ++path)
        for (StreamRun& r : runs)
            if (!check_submission(*gpu, r, path == 1))
                return 1;
    for (StreamRun& r : runs)
    {
        r.cmd.record_clone(r.output, r.actual[0], r.opt);
        r.cmd.record_clone(r.input, r.actual[1], r.opt);
    }
    for (StreamRun& r : runs)
    {
        if (r.cmd.submit_and_wait() != 0)
            return 1;
        for (int path = 0; path < 2; ++path)
        {
            const ncnn::Mat& raw = r.actual[path];
            if (raw.empty() || raw.dims != 1 || raw.w != r.reference.w || raw.elemsize != r.input.elemsize)
                return 1;
            const ncnn::Mat result = decode(raw, precision);
            if (result.empty())
                return 1;
            for (int j = 0; j < r.reference.w; ++j)
                if (result[j] != r.reference[j])
                {
                    std::fprintf(stderr, "ReLU %s stream=%p index=%d actual=%g reference=%g\n",
                                 path ? "inplace" : "forward", (void*)r.stream, j, result[j], r.reference[j]);
                    return 1;
                }
        }
    }
    std::printf("ReLU %s streams=%p,%p captured kernels per stream: forward=1 inplace=1 CPU checks=4 PASS\n",
                precision_name(precision), (void*)runs[0].stream, (void*)runs[1].stream);
    return 0;
}

} // namespace cuda_test
#endif // NCNN_CUDA
