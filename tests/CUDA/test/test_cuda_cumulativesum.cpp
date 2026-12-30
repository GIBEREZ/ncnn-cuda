// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "command.h"
#include "gpu.h"
#include <cstring>
#include <memory>

namespace test_cuda_cumulativesum {

using namespace cuda_test;

extern const char layer[] = "CumulativeSum";

static int test_cuda_cumulativesum(const ncnn::Mat& a, int axis)
{
    ncnn::ParamDict pd;
    pd.set(0, axis);
    return test_layer(layer, pd, {}, a, "axis=%d", axis);
}

static int test_cuda_cumulativesum_axis()
{
    const ncnn::Mat a = RandomMat(3, 2, 5, 7);
    return 0
           || test_cuda_cumulativesum(RandomMat(129), 0)
           || test_cuda_cumulativesum(RandomMat(13, 17), 1)
           || test_cuda_cumulativesum(a, 0)
           || test_cuda_cumulativesum(a, 1)
           || test_cuda_cumulativesum(a, 2)
           || test_cuda_cumulativesum(a, 3)
           || test_cuda_cumulativesum(RandomMat(1), -2)
           || test_cuda_cumulativesum(RandomMat(1024), 0)
           || test_cuda_cumulativesum(RandomMat(1025), 0)
           || test_cuda_cumulativesum(RandomMat(124, 5), 1)
           || test_cuda_cumulativesum(RandomMat(128, 5), 1)
           || test_cuda_cumulativesum(RandomMat(129, 5), 1)
           || test_cuda_cumulativesum(make_input(ncnn::Mat(100003)), -1)
           || test_cuda_cumulativesum(RandomMat(17, 35), -2)
           || test_cuda_cumulativesum(RandomMat(256, 128), -1)
           || test_cuda_cumulativesum(RandomMat(65, 5, 3), 0)
           || test_cuda_cumulativesum(RandomMat(65, 5, 3), -2)
           || test_cuda_cumulativesum(RandomMat(65, 5, 3), -1)
           || test_cuda_cumulativesum(RandomMat(33, 3, 2, 5), -3)
           || test_cuda_cumulativesum(RandomMat(32, 24, 8, 16), -1);
}

// Capture independently on two command streams. Only work submitted to the
// owning stream is replayed. Queue both readbacks before waiting on either.
static int check_cumulativesum_streams(Precision precision)
{
    int index;
    if (cudaGetDevice(&index) != cudaSuccess)
        return 1;
    const ncnn::CudaDevice* device = ncnn::get_gpu_device_cuda(index);
    std::unique_ptr<ncnn::Layer> cpu(ncnn::create_layer_naive(layer));
    std::unique_ptr<ncnn::Layer> gpu(ncnn::create_layer_cuda(layer));
    if (!device || !cpu || !gpu || !gpu->support_cuda)
        return 1;
    gpu->cudadev = device;

    ncnn::ParamDict pd;
    pd.set(0, 0);
    if (cpu->load_param(pd) || gpu->load_param(pd))
        return 1;
    ncnn::CudaCompute first(device), second(device);
    ncnn::CudaCompute* commands[] = {&first, &second};
    ncnn::CudaMat input[2], output[2];
    ncnn::Mat reference[2], actual[2], inplace[2];
    cudaStream_t streams[2];
    for (int i = 0; i < 2; ++i)
    {
        ncnn::CudaCompute& cmd = *commands[i];
        if (cmd.get_stream(streams[i]) || !streams[i])
            return 1;
        ncnn::Option opt = fp32_options();
        opt.use_cuda = true;
        opt.cuda_device_index = index;
        opt.use_fp16_storage = precision == Precision::fp16;
        opt.use_bf16_storage = precision == Precision::bf16;
        opt.blob_cudaallocator = opt.workspace_cudaallocator = cmd.blob_allocator();

        // Exact periodic sums isolate stream and workspace mistakes from
        // differences in the ordering of floating-point additions.
        ncnn::Mat values(100003);
        for (int j = 0; j < values.w; j++)
            values[j] = (float)((j + i) % 7 - 3);
        ncnn::Mat expected = values.clone();
        if (cpu->forward_inplace(expected, fp32_options()))
            return 1;
        reference[i] = encode(expected, precision);
        cmd.record_clone(encode(values, precision), input[i], opt);
        const ncnn::CudaMat* bindings[] = {&input[i]};
        if (input[i].empty() || cmd.record_graph(bindings, 1, 2u << 20, [&](cudaStream_t stream) {
                if (stream != streams[i] || gpu->forward(input[i], output[i], cmd, opt))
                    return 1;
                return gpu->forward_inplace(input[i], cmd, opt);
            }) != 0)
            return 1;
        if (cmd.replay_graph())
            return 1;
        cmd.record_clone(output[i], actual[i], opt);
        cmd.record_clone(input[i], inplace[i], opt);
    }

    if (streams[0] == streams[1] || input[0].gpu_data == input[1].gpu_data)
        return 1;
    for (int i = 0; i < 2; ++i)
    {
        if (commands[i]->submit_and_wait())
            return 1;
        const size_t bytes = (size_t)reference[i].w * reference[i].h * reference[i].elemsize;
        if (actual[i].empty() || actual[i].elemsize != reference[i].elemsize
            || actual[i].w != reference[i].w || actual[i].h != reference[i].h
            || std::memcmp(reference[i].data, actual[i].data, bytes))
            return 1;
        if (inplace[i].empty() || inplace[i].w != reference[i].w || inplace[i].elemsize != reference[i].elemsize
            || std::memcmp(reference[i].data, inplace[i].data, bytes))
            return 1;
    }
    return 0;
}

int run()
{
    return test_cuda_cumulativesum_axis()
           || test_check("two command streams with graph replay", check_cumulativesum_streams);
}

} // namespace test_cuda_cumulativesum
#endif // NCNN_CUDA
