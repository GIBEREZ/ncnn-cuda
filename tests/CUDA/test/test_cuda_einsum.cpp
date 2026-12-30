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

namespace test_cuda_einsum {

using namespace cuda_test;

extern const char layer[] = "Einsum";

static ncnn::ParamDict equation(const std::string& text)
{
    ncnn::Mat codes((int)text.size());
    int* dst = codes;
    for (size_t i = 0; i < text.size(); ++i)
        dst[i] = text[i];
    ncnn::ParamDict pd;
    pd.set(0, codes);
    return pd;
}

static int test_einsum(const char* text, const std::vector<ncnn::Mat>& inputs)
{
    return test_layer(layer, equation(text), {}, inputs, 1, "equation=%s", text);
}

static int check_submission(Precision precision, const ncnn::ParamDict& pd, std::vector<ncnn::Mat> (*inputs)(),
                            const char* algorithm, int expected_kernels, int block_width = 0)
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
        if (cpu->forward(decoded, r.reference, fp32_options()))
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
        auto submit = [&]() { return gpu->forward(r.uploaded, r.output, r.cmd, r.opt); };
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
            found |= std::strstr(symbol, algorithm) != nullptr && (!block_width || params.blockDim.x == (unsigned int)block_width);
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
    const auto short_matrix = []() { return std::vector<ncnn::Mat>{RandomMat(13, 7, 3), RandomMat(5, 13, 3)}; };
    const auto long_list = []() {
        std::vector<ncnn::Mat> inputs;
        for (int i = 0; i < 9; ++i)
            inputs.push_back(RandomMat(19));
        return inputs;
    };
    return check_submission(precision, equation("ijl,ilk->ijk"), short_matrix, "einsum_short_kernel", 1)
           || check_submission(precision, equation("ij->i"), []() { return std::vector<ncnn::Mat>{RandomMat(127, 7)}; }, "einsum_short_kernel", 1)
           || check_submission(precision, equation("ij->i"), []() { return std::vector<ncnn::Mat>{RandomMat(128, 7)}; }, "einsum_reduce_kernel", 1)
           || check_submission(precision, equation("ij->i"), []() { return std::vector<ncnn::Mat>{RandomMat(256, 7)}; }, "einsum_reduce_kernel", 1)
           || check_submission(precision, equation("ik,kj->ij"), []() { return std::vector<ncnn::Mat>{RandomMat(15, 16), RandomMat(16, 15)}; }, "einsum_short_kernel", 1)
           || check_submission(precision, equation("ik,kj->ij"), []() { return std::vector<ncnn::Mat>{RandomMat(16, 16), RandomMat(16, 16)}; },
                               "einsum_matrix_kernel", 1, precision == Precision::fp32 ? 16 : 8)
           || check_submission(precision, equation("ijl,ilk->ijk"), []() { return std::vector<ncnn::Mat>{RandomMat(18, 21, 3), RandomMat(22, 18, 3)}; },
                               "einsum_matrix_kernel", 1, precision == Precision::fp32 ? 16 : 8)
           || check_submission(precision, equation("ikj->ij"), []() { return std::vector<ncnn::Mat>{RandomMat(31, 23, 5)}; }, "einsum_short_kernel", 1)
           || check_submission(precision, equation("ikj->ij"), []() { return std::vector<ncnn::Mat>{RandomMat(32, 23, 5)}; }, "einsum_rows_kernel", 1)
           || check_submission(precision, equation("ilk,ijl->ijk"), []() { return std::vector<ncnn::Mat>{RandomMat(21, 17, 3), RandomMat(17, 19, 3)}; }, "einsum_matrix_kernel", 1)
           || check_submission(precision, equation("ijkl->i"), []() { return std::vector<ncnn::Mat>{RandomMat(7, 5, 3, 2)}; }, "einsum_kernel", 1)
           || check_submission(precision, equation("i,i,i,i,i,i,i,i,i->i"), long_list, "einsum_descriptors_kernel", 3);
}

static int test_unary()
{
    for (const char* text : {"ij->i", "ji->i", "ji->ij", "ij->ij", "ix->i"})
        if (test_einsum(text, {RandomMat(27, 32)}))
            return 1;
    for (const char* text : {"ijk->i", "jik->i", "jki->i", "ikj->ij", "kij->ij", "ijk->ij", "kji->ijk"})
        if (test_einsum(text, {RandomMat(17, 14, 32)}))
            return 1;
    for (const char* text : {"jkli->i", "jkil->i", "jikl->i", "ijkl->i", "iklj->ij", "klij->ij", "kijl->ij",
                             "ijkl->ij", "ijlk->ijk", "lijk->ijk", "ijkl->ijk", "kjil->ijkl", "lkji->ijkl"})
        if (test_einsum(text, {RandomMat(17, 14, 9, 32)}))
            return 1;
    return test_einsum("i->i", {RandomMat(1)})
           || test_einsum("ii", {RandomMat(1, 1)})
           || test_einsum("ii", {RandomMat(32, 32)})
           || test_einsum("ii", {RandomMat(513, 513)})
           || test_einsum("ii->i", {RandomMat(23, 23)})
           || test_einsum("iji->ij", {RandomMat(7, 3, 7)})
           || test_einsum("ijjj->i", {RandomMat(5, 5, 5, 3)})
           || test_einsum("ij->i", {RandomMat(8193, 9)})
           || test_einsum("ijk->i", {RandomMat(128, 64, 8)});
}

static int test_contractions()
{
    return test_einsum("ij,j->i", {RandomMat(12, 28), RandomMat(12)})
           || test_einsum("ij,j->i", {RandomMat(1025, 37), RandomMat(1025)})
           || test_einsum("k,ijk->ij", {RandomMat(14), RandomMat(14, 7, 16)})
           || test_einsum("i,j->ij", {RandomMat(27), RandomMat(32)})
           || test_einsum("i,j,k,l->ijkl", {RandomMat(7), RandomMat(2), RandomMat(11), RandomMat(16)})
           || test_einsum("ij,ij->ij", {RandomMat(7, 5), RandomMat(7, 5)})
           || test_einsum("ik,kj->ij", {RandomMat(37, 17), RandomMat(41, 37)})
           || test_einsum("ik,kj->ij", {RandomMat(64, 64), RandomMat(64, 64)})
           || test_einsum("ijl,ilk->ijk", {RandomMat(5, 2, 3), RandomMat(4, 5, 3)})
           || test_einsum("ilk,ijl->ijk", {RandomMat(4, 5, 3), RandomMat(5, 2, 3)})
           || test_einsum("ijl,ilk->ijk", {RandomMat(33, 29, 5), RandomMat(35, 33, 5)})
           || test_einsum("ijkm,ijml->ijkl", {RandomMat(13, 7, 3, 2), RandomMat(9, 13, 3, 2)})
           || test_einsum("ik,jkl,il->ij", {RandomMat(15, 12), RandomMat(24, 15, 13), RandomMat(24, 12)})
           || test_einsum("imnj,kmln->ijkl", {RandomMat(7, 5, 3, 2), RandomMat(5, 17, 3, 11)})
           || test_einsum("ix,xx,x->i", {RandomMat(5, 3), RandomMat(5, 5), RandomMat(5)})
           || test_einsum("ijkl,mnop,qrst,uvwx->ijkl", {RandomMat(2, 2, 2, 2), RandomMat(2, 2, 2, 2),
                                                      RandomMat(2, 2, 2, 2), RandomMat(2, 2, 2, 2)});
}

int run()
{
    std::vector<ncnn::Mat> many;
    for (int i = 0; i < 17; ++i)
        many.push_back(RandomMat(19));
    return test_unary()
           || test_contractions()
           || test_einsum("i,i,i,i,i,i,i,i,i,i,i,i,i,i,i,i,i->i", many)
           || test_check("two independent streams", check_streams);
}

} // namespace test_cuda_einsum
#endif // NCNN_CUDA
