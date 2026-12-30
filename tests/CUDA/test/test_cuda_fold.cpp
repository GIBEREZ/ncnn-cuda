// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "command.h"
#include "gpu.h"
#include "layer_case.h"
#include <cstdio>
#include <cstring>
#include <memory>

namespace test_cuda_fold {

using namespace cuda_test;

extern const char layer[] = "Fold";

static ncnn::ParamDict geometry(int w, int h, int kw, int kh, int dx, int dy, int sx, int sy,
                                int left, int right, int top, int bottom)
{
    ncnn::ParamDict pd;
    pd.set(1, kw);
    pd.set(11, kh);
    pd.set(2, dx);
    pd.set(12, dy);
    pd.set(3, sx);
    pd.set(13, sy);
    pd.set(4, left);
    pd.set(15, right);
    pd.set(14, top);
    pd.set(16, bottom);
    pd.set(20, w);
    pd.set(21, h);
    return pd;
}

static int test_fold(int w, int h, int c, int kw, int kh, int dx, int dy, int sx, int sy,
                     int left, int right, int top, int bottom)
{
    const int nx = (w + left + right - 1 - (kw - 1) * dx) / sx + 1;
    const int ny = (h + top + bottom - 1 - (kh - 1) * dy) / sy + 1;
    const ncnn::ParamDict pd = geometry(w, h, kw, kh, dx, dy, sx, sy, left, right, top, bottom);
    return test_layer(layer, pd, {}, RandomMat(nx * ny, c * kw * kh),
                      "output=%dx%dx%d kernel=%dx%d dilation=%dx%d stride=%dx%d pad=%d,%d,%d,%d",
                      w, h, c, kw, kh, dx, dy, sx, sy, left, right, top, bottom);
}

static int check_submission(Precision precision, const ncnn::ParamDict& pd, std::vector<ncnn::Mat> (*inputs)(),
                            const char* algorithm, int expected_kernels)
{
    int device_index;
    if (cudaGetDevice(&device_index) != cudaSuccess)
        return 1;
    const ncnn::CudaDevice* device = ncnn::get_gpu_device_cuda(device_index);
    std::unique_ptr<ncnn::Layer> cpu(ncnn::create_layer_naive(layer));
    std::unique_ptr<ncnn::Layer> gpu(ncnn::create_layer_cuda(layer));
    if (!device || !device->is_valid() || !cpu || !gpu)
        return 1;
    gpu->cudadev = device;
    if (cpu->load_param(pd) || gpu->load_param(pd) || !gpu->support_cuda || gpu->support_inplace)
        return 1;

    struct Run
    {
        explicit Run(const ncnn::CudaDevice* device) : cmd(device) {}
        ncnn::CudaCompute cmd;
        ncnn::Option opt = fp32_options();
        cudaStream_t stream = nullptr;
        std::vector<ncnn::Mat> input, reference;
        std::vector<ncnn::CudaMat> uploaded, output;
        ncnn::Mat actual;
    };
    Run streams[] = {Run(device), Run(device)};
    for (Run& r : streams)
    {
        if (r.cmd.get_stream(r.stream) || !r.stream || !r.cmd.blob_allocator())
            return 1;
        r.opt.use_cuda = true;
        r.opt.cuda_device_index = device_index;
        r.opt.use_fp16_storage = precision == Precision::fp16;
        r.opt.use_bf16_storage = precision == Precision::bf16;
        r.opt.blob_cudaallocator = r.opt.workspace_cudaallocator = r.cmd.blob_allocator();
        r.input = inputs();
        r.uploaded.resize(r.input.size());
        r.output.resize(1);
        r.reference.resize(1);
        std::vector<ncnn::Mat> decoded;
        for (size_t i = 0; i < r.input.size(); ++i)
        {
            r.input[i] = encode(r.input[i], precision);
            r.cmd.record_clone(r.input[i], r.uploaded[i], r.opt);
            decoded.push_back(decode(r.input[i], precision));
            if (r.uploaded[i].empty() || decoded.back().empty())
                return 1;
        }
        if (cpu->forward(decoded[0], r.reference[0], fp32_options()))
            return 1;
        r.reference[0] = encode(r.reference[0], precision);
        r.output[0].create_like(r.reference[0], r.opt.blob_cudaallocator);
        if (r.output[0].empty())
            return 1;
    }
    if (streams[0].stream == streams[1].stream || streams[0].uploaded[0].gpu_data == streams[1].uploaded[0].gpu_data)
        return 1;

    // Capture only forward to prove which command owns the kernel launches.
    // Then queue both independent calls and downloads before either wait.
    for (Run& r : streams)
    {
        auto submit = [&]() { return gpu->forward(r.uploaded[0], r.output[0], r.cmd, r.opt); };
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(r.stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess)
            return 1;
        const int ret = submit();
        const cudaError_t end = cudaStreamEndCapture(r.stream, &graph);
        size_t count = 0;
        bool valid = !ret && end == cudaSuccess && graph && cudaGraphGetNodes(graph, nullptr, &count) == cudaSuccess;
        std::vector<cudaGraphNode_t> nodes(count);
        if (valid)
            valid = cudaGraphGetNodes(graph, nodes.data(), &count) == cudaSuccess;
        int kernels = 0;
        int copies = 0;
        bool found = false;
        for (cudaGraphNode_t node : nodes)
        {
            cudaGraphNodeType type;
            if (!valid || cudaGraphNodeGetType(node, &type) != cudaSuccess)
            {
                valid = false;
                break;
            }
            if (type == cudaGraphNodeTypeMemcpy)
            {
                ++copies;
                found = !std::strcmp(algorithm, "copy");
            }
            if (type != cudaGraphNodeTypeKernel)
                continue;
            ++kernels;
#if CUDART_VERSION >= 13000
            cudaKernelNodeParams params = {};
            const char* symbol = nullptr;
            if (cudaGraphKernelNodeGetParams(node, &params) != cudaSuccess
                || cudaFuncGetName(&symbol, params.func) != cudaSuccess || !symbol)
            {
                valid = false;
                break;
            }
            found |= std::strstr(symbol, algorithm) != nullptr;
#else
            found = true;
#endif
        }
        if (graph && cudaGraphDestroy(graph) != cudaSuccess)
            return 1;
        if (!valid || !found || kernels != expected_kernels || copies != (expected_kernels == 0 ? 1 : 0))
        {
            std::fprintf(stderr, "%s capture expected %s kernels=%d copies=%d found=%d valid=%d end=%s\n",
                         layer, algorithm, kernels, copies, (int)found, (int)valid, cudaGetErrorString(end));
            return 1;
        }
        if (submit())
            return 1;
    }
    for (Run& r : streams)
        r.cmd.record_clone(r.output[0], r.actual, r.opt);
    const CaseOptions options{precision, Path::forward};
    const std::vector<ncnn::Mat> weights;
    for (Run& r : streams)
    {
        const LayerCase c{layer, precision, pd, weights, r.input, r.reference, options};
        if (r.cmd.submit_and_wait() || !matches(r.actual, r.reference[0], c))
            return 1;
    }
    std::printf("%s %s streams=%p,%p algorithm=%s kernels_per_stream=%d CPU checks=2 PASS\n",
                layer, precision_name(precision),
                (void*)streams[0].stream, (void*)streams[1].stream, algorithm, expected_kernels);
    return 0;
}

static int check_streams(Precision precision)
{
    return check_submission(precision, geometry(13, 7, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1),
                            []() { return std::vector<ncnn::Mat>{RandomMat(91, 27)}; }, "fold_stencil_kernel", 1)
           || check_submission(precision, geometry(13, 7, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0),
                               []() { return std::vector<ncnn::Mat>{RandomMat(91, 3)}; }, "copy", 0)
           || check_submission(precision, geometry(16, 8, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0),
                               []() { return std::vector<ncnn::Mat>{RandomMat(128, 3)}; }, "copy", 0)
           || check_submission(precision, geometry(16, 8, 4, 2, 1, 1, 4, 2, 0, 0, 0, 0),
                               []() { return std::vector<ncnn::Mat>{RandomMat(16, 24)}; }, "fold_columns_kernel", 1)
           || check_submission(precision, geometry(16, 8, 4, 2, 2, 1, 4, 2, 0, 0, 0, 0),
                               []() { return std::vector<ncnn::Mat>{RandomMat(12, 24)}; }, "fold_kernel", 1);
}

int run()
{
    ncnn::ParamDict pd;
    pd.set(1, 3);
    pd.set(20, 5);
    return test_layer(layer, pd, {}, RandomMat(9, 18), "default square kernel and output")
           || test_fold(1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0)
           || test_fold(1, 1, 3, 3, 3, 1, 1, 1, 1, 2, 2, 2, 2)
           || test_fold(22, 22, 12, 3, 3, 1, 1, 1, 1, 0, 0, 0, 0)
           || test_fold(18, 17, 12, 4, 2, 1, 1, 1, 2, 2, 2, 2, 2)
           || test_fold(11, 5, 6, 3, 2, 2, 1, 1, 1, 4, 4, 2, 2)
           || test_fold(19, 17, 3, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0)
           || test_fold(37, 13, 4, 1, 1, 1, 1, 4, 2, 2, 3, 1, 0)
           || test_fold(15, 9, 2, 2, 2, 1, 1, 2, 2, 0, 0, 0, 0)
           || test_fold(31, 33, 7, 3, 3, 1, 1, 2, 2, 0, 2, 2, 1)
           || test_fold(32, 45, 7, 3, 3, 2, 2, 1, 1, 2, 2, 2, 2)
           || test_fold(17, 21, 5, 3, 3, 3, 2, 4, 4, 6, 1, 3, 7)
           || test_fold(31, 18, 7, 5, 5, 1, 1, 1, 1, 2, 2, 2, 2)
           || test_fold(8, 9, 3, 7, 6, 2, 2, 3, 2, 10, 6, 3, 2)
           || test_fold(64, 32, 3, 8, 8, 1, 1, 8, 8, 0, 0, 0, 0)
           || test_fold(127, 71, 9, 7, 3, 1, 1, 1, 1, 2, 4, 1, 1)
           || test_fold(1, 1, 65537, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0)
           || test_check("two independent streams", check_streams);
}

} // namespace test_cuda_fold
#endif // NCNN_CUDA
