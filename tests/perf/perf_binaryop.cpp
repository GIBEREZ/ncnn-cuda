// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "platform.h"
#if NCNN_CUDA
#include <cuda_runtime_api.h>
#endif
#include "perfutil.h"

#include "layer_type.h"

#include <cstdio>
#include <cstring>
#include <memory>

#if NCNN_CUDA && defined(_WIN32)
#include <windows.h>
#endif

static const char* op_type_name(int op_type)
{
    static const char* names[] = {"Add", "Sub", "Mul", "Div", "Max", "Min"};
    if (op_type >= 0 && op_type < 6)
        return names[op_type];
    return "Op";
}

static void format_shape(char* buf, int bufsize, const ncnn::Mat& m)
{
    if (m.dims == 1)
        snprintf(buf, bufsize, "[%d]", m.w);
    else if (m.dims == 2)
        snprintf(buf, bufsize, "[%d,%d]", m.w, m.h);
    else if (m.dims == 3)
        snprintf(buf, bufsize, "[%d,%d,%d]", m.w, m.h, m.c);
    else if (m.dims == 4)
        snprintf(buf, bufsize, "[%d,%d,%d,%d]", m.w, m.h, m.d, m.c);
    else
        snprintf(buf, bufsize, "[empty]");
}

static void build_tag(char* tag, int tagsize, const std::vector<ncnn::Mat>& inputs, const char* params)
{
    int pos = 0;
    for (size_t i = 0; i < inputs.size() && pos < tagsize; i++)
    {
        if (i > 0)
            pos += snprintf(tag + pos, tagsize - pos, ",");

        char shape[64];
        format_shape(shape, sizeof(shape), inputs[i]);
        pos += snprintf(tag + pos, tagsize - pos, "%s", shape);
    }

    if (pos > tagsize - 1)
        pos = tagsize - 1;

    while (pos < 32 && pos < tagsize - 1)
        tag[pos++] = ' ';

    snprintf(tag + pos, tagsize - pos, "  %s", params ? params : "");
}

#if NCNN_CUDA && defined(_WIN32)
static bool running_binaryop_cuda_worker()
{
    const char* command_line = GetCommandLineA();
    return command_line && strstr(command_line, "--worker cuda ") != 0;
}

static int measure_binaryop_cuda(const std::vector<ncnn::Mat>& inputs, int op_type, double& average_ms)
{
    if ((op_type != 0 && op_type != 2) || inputs.empty() || inputs.size() > 2 || cudaSetDevice(0) != cudaSuccess)
        return -1;

    ncnn::ParamDict pd;
    pd.set(0, op_type);
    pd.set(1, inputs.size() == 1 ? 1 : 0);
    pd.set(2, 0.5f);

    std::unique_ptr<ncnn::Layer> op(ncnn::create_layer_cuda(ncnn::LayerType::BinaryOp));
    if (!op || op->load_param(pd) || !op->support_cuda)
        return -1;

    ncnn::Option opt;
    opt.lightmode = true;
    opt.num_threads = 1;
    opt.use_packing_layout = false;
    opt.use_cuda = true;

    std::vector<ncnn::Mat> weights;
    ncnn::ModelBinFromMatArray model(weights.data());
    if (op->load_model(model))
        return -1;

    std::vector<ncnn::CudaMat> device_inputs(inputs.size());
    std::vector<ncnn::CudaMat> outputs(1);
    for (size_t i = 0; i < inputs.size(); i++)
    {
        device_inputs[i].create_like(inputs[i]);
        if (device_inputs[i].empty()
                || cudaMemcpy(device_inputs[i].gpu_data, inputs[i].data, device_inputs[i].total() * device_inputs[i].elemsize, cudaMemcpyHostToDevice) != cudaSuccess)
            return -1;
    }

    std::vector<ncnn::CudaMat> inplace_inputs(op->support_inplace ? 1 : 0);
    for (size_t i = 0; i < inplace_inputs.size(); i++)
    {
        inplace_inputs[i].create_like(device_inputs[i]);
        if (inplace_inputs[i].empty())
            return -1;
    }

    cudaEvent_t start = 0;
    cudaEvent_t end = 0;
    if (cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&end) != cudaSuccess)
    {
        if (start)
            cudaEventDestroy(start);
        if (end)
            cudaEventDestroy(end);
        return -1;
    }

    double total_ms = 0.;
    int error = 0;
    const int warmup_count = 10;
    const int run_count = PERF_ALL_AVG_RUN_COUNT;
    for (int i = -warmup_count; i < run_count && error == 0; i++)
    {
        if (op->support_inplace
                && cudaMemcpyAsync(inplace_inputs[0].gpu_data, device_inputs[0].gpu_data, device_inputs[0].total() * device_inputs[0].elemsize, cudaMemcpyDeviceToDevice) != cudaSuccess)
        {
            error = -1;
            break;
        }

        if (cudaEventRecord(start) != cudaSuccess)
        {
            error = -1;
            break;
        }

        if (op->support_inplace)
            error = op->forward_inplace(inplace_inputs[0], opt);
        else
            error = op->forward(device_inputs, outputs, opt);

        if (error || cudaGetLastError() != cudaSuccess || cudaEventRecord(end) != cudaSuccess
                || cudaEventSynchronize(end) != cudaSuccess)
        {
            error = -1;
            break;
        }

        float elapsed_ms = 0.f;
        if (cudaEventElapsedTime(&elapsed_ms, start, end) != cudaSuccess)
        {
            error = -1;
            break;
        }

        const std::vector<ncnn::CudaMat>& result_blobs = op->support_inplace ? inplace_inputs : outputs;
        for (size_t j = 0; j < result_blobs.size(); j++)
        {
            if (result_blobs[j].empty())
                error = -1;
        }

        if (i >= 0)
            total_ms += elapsed_ms;
    }

    cudaEventDestroy(start);
    cudaEventDestroy(end);

    if (error)
        return -1;

    average_ms = total_ms / run_count;
    return 0;
}

static void report_cuda_result(const std::vector<ncnn::Mat>& inputs, const char* params, int op_type)
{
    char tag[256];
    build_tag(tag, sizeof(tag), inputs, params);

    double average_ms = 0.;
    if (measure_binaryop_cuda(inputs, op_type, average_ms) == 0)
        printf("NCNN_PERF\t%s\t%.8f\n", tag, average_ms);
    else
        printf("NCNN_PERF\t%s\tFAIL\n", tag);
    fflush(stdout);
}
#endif

static void perf_binaryop(const ncnn::Mat& a, const ncnn::Mat& b, int op_type)
{
    ncnn::ParamDict pd;
    pd.set(0, op_type);
    pd.set(1, 0);
    pd.set(2, 0.f);

    std::vector<ncnn::Mat> weights(0);

    std::vector<ncnn::Mat> inputs(2);
    inputs[0] = a;
    inputs[1] = b;

#if NCNN_CUDA && defined(_WIN32)
    if (running_binaryop_cuda_worker())
    {
        char params[64];
        snprintf(params, sizeof(params), "%s", op_type_name(op_type));
        report_cuda_result(inputs, params, op_type);
        return;
    }
#endif

    perf_layer("BinaryOp", pd, weights, inputs, 1, "%s", op_type_name(op_type));
}

static void perf_binaryop_scalar(const ncnn::Mat& a, int op_type)
{
    ncnn::ParamDict pd;
    pd.set(0, op_type);
    pd.set(1, 1);
    pd.set(2, 0.5f);

    std::vector<ncnn::Mat> weights(0);

#if NCNN_CUDA && defined(_WIN32)
    if (running_binaryop_cuda_worker())
    {
        std::vector<ncnn::Mat> inputs(1);
        inputs[0] = a;
        char params[64];
        snprintf(params, sizeof(params), "%s scalar", op_type_name(op_type));
        report_cuda_result(inputs, params, op_type);
        return;
    }
#endif

    perf_layer("BinaryOp", pd, weights, a, "%s scalar", op_type_name(op_type));
}

int main()
{
    ncnn::Mat small = PerfMat(13, 13, 16);
    ncnn::Mat m1 = PerfMat(56, 56, 64);
    ncnn::Mat m2 = PerfMat(28, 28, 128);
    ncnn::Mat m3 = PerfMat(14, 14, 256);
    ncnn::Mat yolo1 = PerfMat(80, 80, 64);
    ncnn::Mat yolo2 = PerfMat(40, 40, 128);
    ncnn::Mat yolo3 = PerfMat(20, 20, 256);
    ncnn::Mat channel_vector = PerfMat(1, 1, 64);
    ncnn::Mat row_vector = PerfMat(1, 56, 64);

    perf_binaryop(small, small, 0);
    perf_binaryop(m1, m1, 0);
    perf_binaryop(m2, m2, 0);
    perf_binaryop(m3, m3, 0);
    perf_binaryop(yolo1, yolo1, 0);
    perf_binaryop(yolo2, yolo2, 0);
    perf_binaryop(yolo3, yolo3, 0);
    perf_binaryop(m1, channel_vector, 0);
    perf_binaryop(m1, row_vector, 0);
    perf_binaryop(m1, m1, 2);
    perf_binaryop_scalar(m1, 0);

    const int sizes[] = {10, 20, 40};
    for (int side : sizes)
        perf_binaryop(PerfMat(side, side, 96), PerfMat(side, side, 96, 0.2f), 0);

    perf_binaryop(PerfMat(1), PerfMat(1, 0.2f), 0);
    perf_binaryop(PerfMat(7, 5, 3), PerfMat(7, 5, 3, 0.2f), 0);

    return 0;
}
