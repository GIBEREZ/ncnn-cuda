// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "command.h"
#include "gpu.h"
#include <cstring>
#include <memory>

namespace test_cuda_argmax {

using namespace cuda_test;

extern const char layer[] = "ArgMax";

static int test_cuda_argmax(int size, int topk, int values)
{
    ncnn::Mat a(size);
    // CPU ArgMax scans Mat::total(). The async upload copies only valid elements.
    // Keep the padding below every valid input so it cannot win a tie.
    for (size_t i = size; i < a.total(); i++)
        ((float*)a.data)[i] = -1.f;
    for (int i = 0; i < size; ++i)
        a[i] = float((i * 37 + 11) % size);

    ncnn::ParamDict pd;
    pd.set(0, values);
    pd.set(1, topk);
    return test_layer(layer, pd, {}, a, "topk=%d values=%d", topk, values);
}

static int test_cuda_argmax_ties(int size, int topk)
{
    ncnn::Mat a(size);
    a.fill(-2.f);
    for (int i = 0; i < size; i++)
        a[i] = i % 31 == 0 ? 0.f : -1.f;

    ncnn::ParamDict pd;
    pd.set(0, 1);
    pd.set(1, topk);
    return test_layer(layer, pd, {}, a, "topk=%d values=1 tied maxima", topk);
}

static int test_cuda_argmax_channels()
{
    // A 12-element plane has a 12-element FP32 stride and a 16-element
    // FP16/BF16 stride. Indices must refer to the FP32 reference layout.
    ncnn::Mat a(3, 4, 5);
    for (int q = 0; q < a.c; q++)
        for (int i = 0; i < 12; i++)
            a.channel(q)[i] = (float)(q * 2 - i);

    ncnn::ParamDict pd;
    pd.set(0, 1);
    pd.set(1, 7);
    return test_layer(layer, pd, {}, a, "topk=7 values=1 channel stride");
}

static int test_cuda_argmax_bytes()
{
    ncnn::Mat codes(12, (size_t)1u);
    const signed char endpoints[] = {-128, -127, 0, 127, -1, -128, 126, 127, 0, -1, 63, -127};
    std::memcpy(codes.data, endpoints, sizeof(endpoints));
    ncnn::ParamDict pd;
    pd.set(0, 1);
    pd.set(1, 12);
    return test_layer(layer, pd, {}, codes, "signed endpoints and ties");
}

static int test_cuda_argmax_topk()
{
    return 0
           || test_cuda_argmax(1, 1, 0)
           || test_cuda_argmax(17, 3, 0)
           || test_cuda_argmax(257, 5, 1)
           || test_cuda_argmax(8192, 1, 0)
           || test_cuda_argmax(128, 128, 1)
           || test_cuda_argmax_ties(1024, 5)
           || test_cuda_argmax_ties(1025, 5)
           || test_cuda_argmax_ties(8191, 5)
           || test_cuda_argmax_ties(8192, 5)
           || test_cuda_argmax_ties(8192, 33)
           || test_cuda_argmax_ties(262144, 5)
           || test_cuda_argmax_ties(262145, 5)
           || test_cuda_argmax_ties(100000, 5)
           || test_cuda_argmax_ties(8200, 32)
           || test_cuda_argmax_channels();
}

// Capture independently on two command streams. Only work submitted to the
// owning stream is replayed. Queue both readbacks before waiting on either.
static int check_argmax_streams(Precision precision)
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
    pd.set(0, 1);
    pd.set(1, 5);
    if (cpu->load_param(pd) || gpu->load_param(pd))
        return 1;
    ncnn::CudaCompute first(device), second(device);
    ncnn::CudaCompute* commands[] = {&first, &second};
    ncnn::CudaMat input[2], output[2];
    ncnn::Mat reference[2], actual[2];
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
        opt.use_int8_storage = precision == Precision::int8;
        opt.blob_cudaallocator = opt.workspace_cudaallocator = cmd.blob_allocator();

        ncnn::Mat values(3, 3, 1025);
        values.fill(-100.f);
        for (int q = 0; q < values.c; q++)
            for (int j = 0; j < 9; j++)
                values.channel(q)[j] = (float)((q + j * 3 + i) % 53 - 54);
        if (cpu->forward(values, reference[i], fp32_options()))
            return 1;
        cmd.record_clone(encode(values, precision), input[i], opt);
        const ncnn::CudaMat* bindings[] = {&input[i]};
        if (input[i].empty() || cmd.record_graph(bindings, 1, 2u << 20, [&](cudaStream_t stream) {
                if (stream != streams[i] || gpu->forward(input[i], output[i], cmd, opt))
                    return 1;
                return 0;
            }) != 0)
            return 1;
        if (cmd.replay_graph())
            return 1;
        cmd.record_clone(output[i], actual[i], opt);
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
    }
    return 0;
}

int run()
{
    return test_cuda_argmax_topk()
           || (current_precision() == Precision::int8 && test_cuda_argmax_bytes())
           || test_check("two command streams with graph replay", check_argmax_streams);
}

} // namespace test_cuda_argmax
#endif // NCNN_CUDA
