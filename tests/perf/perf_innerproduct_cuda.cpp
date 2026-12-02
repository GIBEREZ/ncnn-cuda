// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include <cuda_runtime_api.h>

#include "layer.h"
#include "modelbin.h"
#include "../testutil.h"

#include <stdio.h>
#include <vector>

static int benchmark_innerproduct(const ncnn::Mat& input, int num_output, int warmup, int iterations)
{
    const int num_input = input.w * input.h * input.d * input.c;

    ncnn::ParamDict pd;
    pd.set(0, num_output);
    pd.set(1, 1);
    pd.set(2, num_input * num_output);
    pd.set(9, 1);

    std::vector<ncnn::Mat> weights(2);
    weights[0].create(num_input * num_output);
    Randomize(weights[0], -0.01f, 0.01f);
    weights[1].create(num_output);
    weights[1].fill(0.01f);

    ncnn::Layer* op = ncnn::create_layer_cuda("InnerProduct");
    if (!op)
        return -1;

    if (op->load_param(pd) != 0)
    {
        delete op;
        return -1;
    }

    ncnn::ModelBinFromMatArray mb(weights.data());
    if (op->load_model(mb) != 0)
    {
        delete op;
        return -1;
    }

    ncnn::Option opt;
    opt.use_cuda = true;

    ncnn::CudaMat input_cuda(input);
    ncnn::CudaMat output_cuda;

    if (op->forward(input_cuda, output_cuda, opt) != 0)
    {
        delete op;
        return -1;
    }

    for (int i = 0; i < warmup; i++)
    {
        if (op->forward(input_cuda, output_cuda, opt) != 0)
        {
            delete op;
            return -1;
        }
    }

    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int i = 0; i < iterations; i++)
    {
        if (op->forward(input_cuda, output_cuda, opt) != 0)
        {
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            delete op;
            return -1;
        }
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float elapsed_ms = 0.f;
    cudaEventElapsedTime(&elapsed_ms, start, stop);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    delete op;

    if (input.dims == 3)
        fprintf(stdout, "input=%dx%dx%d output=%d  %.6f ms\n", input.w, input.h, input.c, num_output, elapsed_ms / iterations);
    else
        fprintf(stdout, "input=%d output=%d  %.6f ms\n", num_input, num_output, elapsed_ms / iterations);

    return 0;
}

int main()
{
    const int warmup = 20;
    const int iterations = 100;

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    fprintf(stdout, "GPU: %s\nBuild: Release\nBatch: 1\nData type: FP32\nWarmup: %d\nIterations: %d\n",
            prop.name, warmup, iterations);

    ncnn::Mat small(256);
    small.fill(0.01f);
    if (benchmark_innerproduct(small, 128, warmup, iterations) != 0)
        return 1;

    ncnn::Mat medium(4096);
    medium.fill(0.01f);
    if (benchmark_innerproduct(medium, 1000, warmup, iterations) != 0)
        return 1;

    ncnn::Mat large(7, 7, 512);
    large.fill(0.01f);
    if (benchmark_innerproduct(large, 4096, warmup, iterations) != 0)
        return 1;

    return 0;
}
