// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#if NCNN_CUDA
#include <cuda_runtime_api.h>
#endif

#include "perfutil.h"

#include "layer_type.h"
#include "modelbin.h"

#include <memory>
#include <stdio.h>
#include <string>

#if NCNN_CUDA && defined(_WIN32)
#include <windows.h>
#endif

static void perf_packing_tag(char* tag, int tag_size, const ncnn::Mat& a, int in_elempack, int out_elempack)
{
    int pos = 0;
    if (a.dims == 1) pos = snprintf(tag, tag_size, "[%d]", a.w);
    if (a.dims == 2) pos = snprintf(tag, tag_size, "[%d,%d]", a.w, a.h);
    if (a.dims == 3) pos = snprintf(tag, tag_size, "[%d,%d,%d]", a.w, a.h, a.c);
    if (a.dims == 4) pos = snprintf(tag, tag_size, "[%d,%d,%d,%d]", a.w, a.h, a.d, a.c);
    while (pos < 32 && pos < tag_size - 1)
        tag[pos++] = ' ';
    snprintf(tag + pos, tag_size - pos, "  in_elempack=%d out_elempack=%d cast=fp32 padding=0", in_elempack, out_elempack);
}

#if NCNN_CUDA && defined(_WIN32)
static bool perf_packing_cuda_worker()
{
    const std::wstring command_line = GetCommandLineW();
    return command_line.find(L"--worker cuda") != std::wstring::npos;
}

static int perf_packing_cuda(const ncnn::Mat& a, int out_elempack)
{
    if (cudaSetDevice(0) != cudaSuccess)
        return -1;

    std::unique_ptr<ncnn::Layer> op(ncnn::create_layer_cuda(ncnn::LayerType::Packing));
    if (!op)
        return -1;

    ncnn::ParamDict pd;
    pd.set(0, out_elempack);
    pd.set(1, 0);
    if (op->load_param(pd) != 0 || !op->support_cuda)
        return -1;

    std::vector<ncnn::Mat> weights;
    ncnn::ModelBinFromMatArray mb(weights.data());
    if (op->load_model(mb) != 0)
        return -1;

    ncnn::Option opt;
    opt.use_cuda = true;
    opt.use_packing_layout = false;

    ncnn::CudaMat input(a);
    ncnn::CudaMat output;
    if (input.empty())
        return -1;

    cudaEvent_t start = 0;
    cudaEvent_t end = 0;
    if (cudaEventCreate(&start) != cudaSuccess || cudaEventCreate(&end) != cudaSuccess)
    {
        if (start) cudaEventDestroy(start);
        if (end) cudaEventDestroy(end);
        return -1;
    }

    double total_ms = 0.;
    int ret = 0;
    for (int i = -10; i < PERF_ALL_AVG_RUN_COUNT; i++)
    {
        if (cudaEventRecord(start) != cudaSuccess
            || op->forward(input, output, opt) != 0
            || cudaGetLastError() != cudaSuccess
            || cudaEventRecord(end) != cudaSuccess
            || cudaEventSynchronize(end) != cudaSuccess)
        {
            ret = -1;
            break;
        }

        float elapsed = 0.f;
        if (cudaEventElapsedTime(&elapsed, start, end) != cudaSuccess)
        {
            ret = -1;
            break;
        }
        if (i >= 0)
            total_ms += elapsed;
    }

    cudaEventDestroy(start);
    cudaEventDestroy(end);
    if (ret != 0)
        return ret;

    char tag[256];
    perf_packing_tag(tag, sizeof(tag), a, (int)(a.elemsize / 4u), out_elempack);
    printf("NCNN_PERF\t%s\t%.8f\n", tag, total_ms / PERF_ALL_AVG_RUN_COUNT);
    fflush(stdout);
    return 0;
}
#endif // NCNN_CUDA && _WIN32

static void perf_packing(int dims, int w, int h, int d, int c, int in_elempack, int out_elempack)
{
    ncnn::Mat a;
    const size_t elemsize = (size_t)in_elempack * 4u;
    if (dims == 1) a.create(w, elemsize, in_elempack);
    if (dims == 2) a.create(w, h, elemsize, in_elempack);
    if (dims == 3) a.create(w, h, c, elemsize, in_elempack);
    if (dims == 4) a.create(w, h, d, c, elemsize, in_elempack);
    a.fill(0.01f);

    ncnn::ParamDict pd;
    pd.set(0, out_elempack);
    pd.set(1, 0);

    std::vector<ncnn::Mat> weights;
#if NCNN_CUDA && defined(_WIN32)
    if (perf_packing_cuda_worker())
    {
        perf_packing_cuda(a, out_elempack);
        return;
    }
#endif

    perf_layer("Packing", pd, weights, a, "in_elempack=%d out_elempack=%d cast=fp32 padding=0", in_elempack, out_elempack);
}

int main()
{
    // H3 DiT packed rows for 832x480: T2VA 124-frame video, FL2VA 56-frame video,
    // and T2VA 124-frame audio.
    perf_packing(2, 5376, 3608, 1, 1, 4, 1);
    perf_packing(2, 5376, 1658, 1, 1, 4, 1);
    perf_packing(2, 5376, 104, 1, 1, 4, 1);

    // NCNN's generic dims and small boundary shapes.
    perf_packing(1, 20, 1, 1, 1, 4, 1);
    perf_packing(2, 19, 17, 1, 1, 4, 1);
    perf_packing(2, 1024, 1024, 1, 1, 4, 1);
    perf_packing(3, 9, 7, 1, 16, 4, 1);
    perf_packing(3, 64, 64, 1, 64, 4, 1);
    perf_packing(4, 9, 7, 10, 16, 4, 1);
    perf_packing(4, 32, 32, 8, 32, 4, 1);

    return 0;
}
