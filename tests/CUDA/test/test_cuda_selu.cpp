// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "command.h"
#include "gpu.h"
#include "layer_case.h"

#include <cmath>
#include <memory>

namespace test_cuda_selu {

using namespace cuda_test;

extern const char layer[] = "SELU";

static int test_cuda_selu(const ncnn::Mat& a, float alpha, float lambda)
{
    ncnn::ParamDict pd;
    pd.set(0, alpha);
    pd.set(1, lambda);
    return test_layer(layer, pd, {}, a, "alpha=%g lambda=%g", alpha, lambda);
}

static int test_cuda_selu_alpha_lambda()
{
    const ncnn::Mat a = RandomMat(129);
    const ncnn::Mat b = RandomMat(7, 5, 3);

    return 0
           || test_cuda_selu(a, 1.67326324f, 1.05070099f)
           || test_cuda_selu(b, 1.67326324f, 1.05070099f)
           || test_cuda_selu(a, 1.f, 0.5f)
           || test_cuda_selu(b, 1.f, 0.5f);
}

// Both commands operate on borrowed channel views. A negative sentinel detects
// writes to padding even when the operation leaves positive inputs unchanged.
static int check_views(Precision precision)
{
    int device_index;
    if (cudaGetDevice(&device_index) != cudaSuccess)
        return 1;
    const ncnn::CudaDevice* device = ncnn::get_gpu_device_cuda(device_index);
    std::unique_ptr<ncnn::Layer> cpu(ncnn::create_layer_naive(layer));
    std::unique_ptr<ncnn::Layer> gpu(ncnn::create_layer_cuda(layer));
    if (!device || !device->is_valid() || !cpu || !gpu || !gpu->support_cuda)
        return 1;

    ncnn::ParamDict pd;
    gpu->cudadev = device;
    if (cpu->load_param(pd) || gpu->load_param(pd))
        return 1;

    struct Run
    {
        explicit Run(const ncnn::CudaDevice* dev) : cmd(dev) {}
        ncnn::CudaCompute cmd;
        cudaStream_t stream = nullptr;
        ncnn::Option opt = fp32_options();
        ncnn::Mat host[2], initial[2], actual[2], expected[2];
        ncnn::CudaMat buffers[2], views[2];
    };
    Run runs[] = {Run(device), Run(device)};
    for (int i = 0; i < 2; ++i)
    {
        Run& r = runs[i];
        r.opt.use_cuda = true;
        r.opt.cuda_device_index = device_index;
        r.opt.use_fp16_storage = precision == Precision::fp16;
        r.opt.use_bf16_storage = precision == Precision::bf16;
        r.opt.blob_cudaallocator = r.opt.workspace_cudaallocator = r.cmd.blob_allocator();
        if (!r.opt.blob_cudaallocator || r.cmd.get_stream(r.stream) || !r.stream)
            return 1;

        ncnn::Mat reference(5, 1, 2);
        const int offset = i;
        for (int j = 0; j < 2; ++j)
        {
            r.host[j].create(32);
            r.host[j].fill(j ? -11.f : -7.f);
        }
        for (int q = 0; q < 2; ++q)
        {
            float* row = reference.channel(q);
            const float values[] = {-1.f - i, -0.f, 0.f, 1.f + q, 2.f + i};
            for (int x = 0; x < 5; ++x)
                row[x] = r.host[0][offset + q * 8 + x] = values[x];
        }
        if (cpu->forward_inplace(reference, fp32_options()))
            return 1;
        for (int j = 0; j < 2; ++j)
        {
            r.initial[j] = encode(r.host[j], precision);
            r.cmd.record_clone(r.initial[j], r.buffers[j], r.opt);
            if (r.buffers[j].empty())
                return 1;
            ncnn::CudaMat& v = r.views[j];
            v.dims = 3;
            v.w = 5;
            v.h = v.d = 1;
            v.c = 2;
            v.cstep = j ? 12 : 8;
            v.elemsize = r.buffers[j].elemsize;
            v.alloc_bytes = v.cstep * v.c * v.elemsize;
            v.gpu_data = static_cast<unsigned char*>(r.buffers[j].gpu_data) + offset * v.elemsize;
            r.expected[j] = r.host[j].clone();
            for (int q = 0; q < v.c; ++q)
            {
                const float* row = reference.channel(q);
                for (int x = 0; x < v.w; ++x)
                    r.expected[j][offset + q * (int)v.cstep + x] = row[x];
            }
        }
    }

    if (runs[0].stream == runs[1].stream)
        return 1;
    for (int path = 0; path < 2; ++path)
    {
        for (Run& r : runs)
        {
            auto submit = [&]() {
                return path ? gpu->forward_inplace(r.views[0], r.cmd, r.opt)
                            : gpu->forward(r.views[0], r.views[1], r.cmd, r.opt);
            };
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(r.stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess)
                return 1;
            const int ret = submit();
            const cudaError_t end = cudaStreamEndCapture(r.stream, &graph);
            size_t count = 0;
            cudaGraphNode_t node;
            cudaGraphNodeType type;
            const bool valid = !ret && end == cudaSuccess && graph
                               && cudaGraphGetNodes(graph, nullptr, &count) == cudaSuccess && count == 1
                               && cudaGraphGetNodes(graph, &node, &count) == cudaSuccess
                               && cudaGraphNodeGetType(node, &type) == cudaSuccess && type == cudaGraphNodeTypeKernel;
            if (graph && cudaGraphDestroy(graph) != cudaSuccess)
                return 1;
            if (!valid || submit())
                return 1;
        }
    }
    for (Run& r : runs)
        for (int j = 0; j < 2; ++j)
            r.cmd.record_clone(r.buffers[j], r.actual[j], r.opt);

    for (Run& r : runs)
    {
        if (r.cmd.submit_and_wait())
            return 1;
        for (int j = 0; j < 2; ++j)
        {
            const ncnn::Mat ref = encode(r.expected[j], precision);
            const CaseOptions options{precision};
            const std::vector<ncnn::Mat> weights, inputs{r.initial[0]}, outputs{ref};
            const LayerCase c{layer, precision, pd, weights, inputs, outputs, options};
            if (!matches(r.actual[j], ref, c))
                return 1;
            const ncnn::Mat result = decode(r.actual[j], precision);
            for (int k = 0; k < result.w; ++k)
            {
                const float expected = r.expected[j][k];
                if (expected == 0.f && std::signbit(expected) != std::signbit(result[k]))
                    return 1;
                if (precision == Precision::fp32 && expected > 0.f && expected != result[k])
                    return 1;
            }
        }
    }
    return 0;
}

int run()
{
    return test_cuda_selu_alpha_lambda()
           || test_layer(layer, {}, {}, make_input(ncnn::Mat(1), 0.f))
           || test_cuda_selu(make_input(ncnn::Mat(33, 3), 4.f), 0.f, -0.75f)
           || test_cuda_selu(make_input(ncnn::Mat(9, 3, 5, 3), 4.f), -1.25f, 1.5f)
           || test_layer(layer, {}, {}, make_input(ncnn::Mat(1025), 4.f))
           || test_check("borrowed views, defaults and two command streams", check_views);
}

} // namespace test_cuda_selu
#endif // NCNN_CUDA
