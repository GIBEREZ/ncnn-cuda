// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "command.h"
#include "gpu.h"

#include <cstring>
#include <memory>

namespace test_cuda_deepcopy {

using namespace cuda_test;

extern const char layer[] = "DeepCopy";

static int test_cuda_deepcopy(const ncnn::Mat& a)
{
    return test_layer(layer, {}, {}, a);
}

static int test_cuda_deepcopy_shapes()
{
    return 0
           || test_cuda_deepcopy(RandomMat(1))
           || test_cuda_deepcopy(RandomMat(129))
           || test_cuda_deepcopy(RandomMat(15, 24))
           || test_cuda_deepcopy(RandomMat(7, 5, 3))
           || test_cuda_deepcopy(RandomMat(3, 4, 5, 7))
           || test_cuda_deepcopy(RandomMat(127, 63, 7))
           || test_cuda_deepcopy(RandomMat(128, 64, 8));
}

// Retaining a previous result must not let a second forward overwrite its bytes.
template<bool capture>
static int test_cuda_deepcopy_reuse(Precision precision)
{
    int index;
    if (cudaGetDevice(&index) != cudaSuccess)
        return 1;
    const ncnn::CudaDevice* device = ncnn::get_gpu_device_cuda(index);
    std::unique_ptr<ncnn::Layer> op(ncnn::create_layer_cuda(layer));
    if (!device || !device->is_valid() || !op || !op->support_cuda)
        return 1;

    op->cudadev = device;
    ncnn::CudaCompute cmd(device);
    ncnn::Option opt = fp32_options();
    opt.use_cuda = true;
    opt.cuda_device_index = index;
    opt.use_fp16_storage = precision == Precision::fp16;
    opt.use_bf16_storage = precision == Precision::bf16;
    opt.use_int8_storage = opt.use_int8_inference = precision == Precision::int8;
    opt.blob_cudaallocator = opt.workspace_cudaallocator = cmd.blob_allocator();
    ncnn::Mat first = encode(RandomMat(257), precision);
    const ncnn::Mat second = encode(RandomMat(257), precision);
    if (first.empty() || second.empty() || !opt.blob_cudaallocator)
        return 1;
    if (precision == Precision::int8)
        for (int i = 0; i < 256; i++)
            static_cast<unsigned char*>(first.data)[i] = (unsigned char)i;

    ncnn::CudaMat a, b, output;
    cmd.record_clone(first, a, opt);
    cmd.record_clone(second, b, opt);
    if (cmd.submit_and_wait() || a.empty() || b.empty())
        return 1;

    if (capture)
    {
        // The graph alone pins the output. Recording must keep its address without a workspace.
        ncnn::CudaCompute other(device);
        output.create_like(a, opt.blob_cudaallocator);
        const void* address = output.gpu_data;
        const ncnn::CudaMat* bindings[] = {&a, &output};
        if (!address || cmd.is_graph_binding(output))
            return 1;
        const int ret = cmd.record_graph(bindings, 2, [&](cudaStream_t) {
            if (!cmd.is_graph_binding(output) || cmd.is_graph_binding(b) || other.is_graph_binding(output))
                return -1;
            return op->forward(a, output, cmd, opt);
        });
        if (ret || output.gpu_data != address || cmd.is_graph_binding(output) || cmd.replay_graph() || cmd.reset())
            return 1;
    }
    else
    {
        output = a;
        if (op->forward(a, output, cmd, opt) || output.gpu_data == a.gpu_data)
            return 1;
    }

    const ncnn::CudaMat saved = output;
    if (capture)
    {
        // The retained view is an additional owner, so the new result must use the workspace.
        const ncnn::CudaMat* bindings[] = {&b, &output};
        if (cmd.record_graph(bindings, 2, output.alloc_bytes, [&](cudaStream_t) {
                return op->forward(b, output, cmd, opt);
            })
            || cmd.replay_graph())
            return 1;
    }
    else if (op->forward(b, output, cmd, opt))
        return 1;

    ncnn::Mat saved_host, output_host;
    cmd.record_clone(saved, saved_host, opt);
    cmd.record_clone(output, output_host, opt);
    if (cmd.submit_and_wait() || saved_host.empty() || output_host.empty())
        return 1;
    return saved.gpu_data == output.gpu_data || b.gpu_data == output.gpu_data
           || saved_host.w != first.w || saved_host.elemsize != first.elemsize
           || output_host.w != second.w || output_host.elemsize != second.elemsize
           || std::memcmp(saved_host.data, first.data, first.w * first.elemsize)
           || std::memcmp(output_host.data, second.data, second.w * second.elemsize);
}

int run()
{
    return 0
           || test_cuda_deepcopy_shapes()
           || test_check("retained-output", test_cuda_deepcopy_reuse<false>)
           || test_check("graph-binding", test_cuda_deepcopy_reuse<true>);
}

} // namespace test_cuda_deepcopy
#endif // NCNN_CUDA
