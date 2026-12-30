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

namespace test_cuda_inversespectrogram {

using namespace cuda_test;

extern const char layer[] = "InverseSpectrogram";

static ncnn::ParamDict transform(int n, int returns, int hop, int win, int window, int center, int norm)
{
    ncnn::ParamDict pd;
    pd.set(0, n);
    pd.set(1, returns);
    pd.set(2, hop);
    pd.set(3, win);
    pd.set(4, window);
    pd.set(5, center);
    pd.set(7, norm);
    return pd;
}

static int test_inversespectrogram(int frames, int n, bool onesided, int returns, int hop, int win, int window, int center, int norm)
{
    const ncnn::ParamDict pd = transform(n, returns, hop, win, window, center, norm);
    return test_layer(layer, pd, {}, RandomMat(2, frames, onesided ? n / 2 + 1 : n),
                      "n_fft=%d onesided=%d returns=%d hop=%d win=%d window=%d center=%d normalized=%d",
                      n, (int)onesided, returns, hop, win, window, center, norm);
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
    ncnn::CudaTransfer transfer(device);
    if (gpu->upload_model(transfer, fp32_options()) || transfer.submit_and_wait())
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
    return check_submission(precision, transform(64, 0, 16, 51, 1, 1, 2),
                            []() { return std::vector<ncnn::Mat>{RandomMat(2, 11, 33)}; }, "inversespectrogram_radix2_kernel", 2)
           || check_submission(precision, transform(31, 0, 8, 31, 0, 1, 1),
                               []() { return std::vector<ncnn::Mat>{RandomMat(2, 7, 31)}; }, "inversespectrogram_table_kernel", 1)
           || check_submission(precision, transform(32, 0, 8, 32, 0, 1, 1),
                               []() { return std::vector<ncnn::Mat>{RandomMat(2, 7, 32)}; }, "inversespectrogram_radix2_kernel", 2)
           || check_submission(precision, transform(45, 0, 8, 45, 1, 1, 2),
                               []() { return std::vector<ncnn::Mat>{RandomMat(2, 7, 23)}; }, "inversespectrogram_mixed_kernel", 2)
           || check_submission(precision, transform(47, 0, 8, 47, 2, 1, 0),
                               []() { return std::vector<ncnn::Mat>{RandomMat(2, 7, 24)}; }, "inversespectrogram_table_kernel", 1)
           || check_submission(precision, transform(65, 0, 8, 65, 2, 1, 0),
                               []() { return std::vector<ncnn::Mat>{RandomMat(2, 7, 33)}; }, "inversespectrogram_kernel", 1)
           || check_submission(precision, transform(3072, 1, 768, 3072, 0, 1, 0),
                               []() { return std::vector<ncnn::Mat>{RandomMat(2, 2, 1537)}; }, "inversespectrogram_mixed_kernel", 2)
           || check_submission(precision, transform(4097, 1, 512, 4097, 0, 1, 0),
                               []() { return std::vector<ncnn::Mat>{RandomMat(2, 1, 2049)}; }, "inversespectrogram_kernel", 1);
}

static int test_window_modes()
{
    for (int window = 0; window <= 2; ++window)
        for (int norm = 0; norm <= 2; ++norm)
            for (int returns = 0; returns <= 2; ++returns)
            {
                if (test_inversespectrogram(9, 32, true, returns, 7, 27, window, 1, norm)
                    || test_inversespectrogram(5, 15, false, returns, 17, 13, window, 0, norm))
                    return 1;
            }
    return 0;
}

int run()
{
    ncnn::ParamDict pd;
    pd.set(0, 16);
    return test_layer(layer, pd, {}, RandomMat(2, 7, 9), "n_fft=16 defaults")
           || test_inversespectrogram(17, 1, true, 0, 1, 1, 0, 1, 0)
           || test_inversespectrogram(39, 17, true, 0, 7, 15, 0, 0, 1)
           || test_inversespectrogram(128, 10, true, 0, 2, 7, 1, 1, 1)
           || test_inversespectrogram(255, 17, false, 1, 14, 17, 2, 0, 0)
           || test_inversespectrogram(124, 55, true, 2, 12, 55, 1, 1, 2)
           || test_window_modes()
           || test_inversespectrogram(1, 1, true, 1, 1, 1, 1, 0, 2)
           || test_inversespectrogram(1, 2, false, 2, 1, 2, 0, 0, 1)
           || test_inversespectrogram(3, 4, true, 0, 1, 4, 1, 1, 0)
           || test_inversespectrogram(1, 7, true, 0, 2, 7, 0, 1, 1)
           || test_inversespectrogram(11, 8, false, 0, 11, 4, 2, 0, 0)
           || test_inversespectrogram(7, 64, true, 2, 19, 63, 1, 0, 1)
           || test_inversespectrogram(5, 128, false, 0, 32, 128, 1, 0, 2)
           || test_inversespectrogram(9, 256, true, 1, 64, 256, 1, 1, 1)
           || test_inversespectrogram(5, 257, false, 0, 73, 251, 2, 1, 0)
           || test_inversespectrogram(11, 400, true, 1, 160, 400, 1, 1, 0)
           || test_inversespectrogram(9, 480, false, 2, 120, 384, 2, 1, 2)
           || test_inversespectrogram(3, 512, true, 0, 128, 512, 1, 1, 1)
           || test_inversespectrogram(3, 1024, true, 2, 256, 1024, 1, 1, 2)
           || test_inversespectrogram(2, 2048, false, 1, 512, 2048, 0, 1, 1)
           || test_inversespectrogram(2, 4096, true, 0, 1024, 4096, 2, 1, 0)
           || test_inversespectrogram(1, 4097, false, 1, 1024, 4097, 2, 1, 1)
           || test_check("two independent streams", check_streams);
}

} // namespace test_cuda_inversespectrogram
#endif // NCNN_CUDA
