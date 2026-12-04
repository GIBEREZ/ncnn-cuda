// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "platform.h"
#if NCNN_CUDA
#include <cuda_runtime_api.h>
#endif

#include "testutil.h"

#include "layer_type.h"

#if NCNN_CUDA
#include <algorithm>
#include <cmath>
#include <memory>
#endif

#if NCNN_VALIDATION
static int test_gemm_load_param()
{
    ncnn::ParamDict base;
    base.set(4, 1);
    base.set(7, 8);
    base.set(9, 8);
    if (test_layer_param(ncnn::LayerType::Gemm, base, 0) != 0)
        return -1;

    return test_layer_param(ncnn::LayerType::Gemm, base, 7, -1, -1);
}
#endif // NCNN_VALIDATION

#if NCNN_CUDA
// M, N and K describe op(A) * op(B). Exercise both dense rows and NCNN's
// padded channels-as-rows layout.
static ncnn::Mat gemm_matrix(int w, int rows, bool channels)
{
    return channels ? RandomMat(w, 1, rows, -0.5f, 0.5f) : RandomMat(w, rows, -0.5f, 0.5f);
}

static int test_gemm_cuda_case(const char* name, int M, int N, int K,
                              bool transA, bool transB, bool transOut, bool out3d,
                              bool a3d, bool b3d, int constant_mask, int broadcast,
                              float alpha = 0.75f, float beta = -0.625f)
{
    ncnn::ParamDict pd;
    pd.set(0, alpha);
    pd.set(1, beta);
    pd.set(2, (int)transA);
    pd.set(3, (int)transB);
    pd.set(4, (constant_mask >> 0) & 1);
    pd.set(5, (constant_mask >> 1) & 1);
    pd.set(6, (constant_mask >> 2) & 1);
    if (constant_mask)
    {
        pd.set(7, M);
        pd.set(8, N);
        pd.set(9, K);
    }
    pd.set(10, broadcast == 5 ? 4 : broadcast);
    pd.set(11, (int)out3d);
    pd.set(12, 1);
    pd.set(13, 1);
    pd.set(14, (int)transOut);

    std::vector<ncnn::Mat> weights;
    std::vector<ncnn::Mat> inputs;
    (constant_mask & 1 ? weights : inputs).push_back(gemm_matrix(transA ? M : K, transA ? K : M, a3d));
    (constant_mask & 2 ? weights : inputs).push_back(gemm_matrix(transB ? K : N, transB ? N : K, b3d));
    ncnn::Mat c;
    switch (broadcast)
    {
    case 0: c = RandomMat(1); break;
    case 1: c = RandomMat(M); break;
    case 2: c = RandomMat(1, M); break;
    case 3: c = RandomMat(N, M); break;
    case 4: c = RandomMat(N, 1); break;
    case 5: c = RandomMat(N); break;
    }
    if (!c.empty())
        (constant_mask & 4 ? weights : inputs).push_back(c);

    std::unique_ptr<ncnn::Layer> cpu(ncnn::create_layer_naive(ncnn::LayerType::Gemm));
    std::unique_ptr<ncnn::Layer> gpu(ncnn::create_layer_cuda(ncnn::LayerType::Gemm));
    ncnn::ModelBinFromMatArray cpu_model(weights.data());
    ncnn::ModelBinFromMatArray gpu_model(weights.data());
    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_packing_layout = false;
    std::vector<ncnn::Mat> expected(1);
    if (!cpu || cpu->load_param(pd) || cpu->load_model(cpu_model) || cpu->forward(inputs, expected, opt))
        return -1;

    opt.use_cuda = true;
    if (!gpu || !gpu->support_cuda || gpu->load_param(pd) || gpu->load_model(gpu_model))
        return -1;

    std::vector<ncnn::CudaMat> device_inputs;
    for (size_t i = 0; i < inputs.size(); i++)
    {
        device_inputs.push_back(ncnn::CudaMat(inputs[i]));
        if (device_inputs.back().empty())
            return -1;
    }
    std::vector<ncnn::CudaMat> device_outputs(1);
    const int ret = gpu->one_blob_only
                    ? gpu->forward(device_inputs[0], device_outputs[0], opt)
                    : gpu->forward(device_inputs, device_outputs, opt);
    const cudaError_t sync = cudaDeviceSynchronize();
    const ncnn::CudaMat& output = device_outputs[0];
    if (ret != 0 || sync != cudaSuccess || output.empty())
    {
        fprintf(stderr, "%s CUDA forward=%d sync=%s output_empty=%d\n",
                name, ret, cudaGetErrorString(sync), (int)output.empty());
        return -1;
    }

    fprintf(stderr, "%s M=%d N=%d K=%d cuda=%dx%dx%dx%d dims=%d cpu=%dx%dx%dx%d dims=%d",
            name, M, N, K, output.w, output.h, output.d, output.c, output.dims,
            expected[0].w, expected[0].h, expected[0].d, expected[0].c, expected[0].dims);
    if (output.dims != expected[0].dims || output.w != expected[0].w || output.h != expected[0].h
            || output.d != expected[0].d || output.c != expected[0].c || output.elemsize != sizeof(float))
    {
        fprintf(stderr, " shape mismatch\n");
        return -1;
    }

    ncnn::Mat actual;
    actual.create_like(output);
    if (actual.empty() || cudaMemcpy(actual.data, output.gpu_data, actual.total() * actual.elemsize, cudaMemcpyDeviceToHost) != cudaSuccess)
        return -1;

    float max_error = 0.f;
    const float* a = actual;
    const float* b = expected[0];
    for (int q = 0; q < actual.c; q++)
    {
        for (int i = 0; i < actual.w * actual.h; i++)
        {
            const float value = a[q * actual.cstep + i];
            if (!std::isfinite(value))
            {
                fprintf(stderr, " non-finite result\n");
                return -1;
            }
            max_error = std::max(max_error, std::fabs(value - b[q * expected[0].cstep + i]));
        }
    }
    const int comparison = CompareMat(expected[0], actual);
    fprintf(stderr, " max_abs_error=%.8g %s\n", max_error, comparison ? "FAIL" : "PASS (CUDA vs CPU)");
    return comparison;
}

static int test_gemm_cuda_errors()
{
    std::unique_ptr<ncnn::Layer> gpu(ncnn::create_layer_cuda(ncnn::LayerType::Gemm));
    ncnn::Option opt;
    opt.use_cuda = true;
    ncnn::ParamDict pd;
    if (!gpu || gpu->load_param(pd))
        return -1;

    std::vector<ncnn::CudaMat> inputs;
    inputs.push_back(ncnn::CudaMat(RandomMat(5, 3)));
    inputs.push_back(ncnn::CudaMat(RandomMat(7, 4)));
    std::vector<ncnn::CudaMat> outputs(1);
    if (gpu->forward(inputs, outputs, opt) == 0 || !outputs[0].empty())
        return -1;
    inputs.pop_back();
    if (gpu->forward(inputs[0], outputs[0], opt) == 0 || !outputs[0].empty())
        return -1;
    fprintf(stderr, "Gemm CUDA rejects mismatched K and missing B\n");
    return 0;
}

static int test_gemm_cuda()
{
    cudaDeviceProp device;
    if (cudaSetDevice(0) != cudaSuccess || cudaGetDeviceProperties(&device, 0) != cudaSuccess)
    {
        fprintf(stderr, "Gemm CUDA test requires a usable CUDA GPU\n");
        return -1;
    }
    fprintf(stderr, "Gemm direct CUDA backend on %s\n", device.name);

    int ret = 0;
    ret |= test_gemm_cuda_case("ViT/Gemm_24", 145, 3072, 768, false, true, false, false, false, false, 6, 4, 1.f, 1.f);
    ret |= test_gemm_cuda_case("ViT/Gemm_26", 145, 768, 3072, false, true, false, false, false, false, 6, 4, 1.f, 1.f);
    ret |= test_gemm_cuda_case("dynamic scalar minimum", 1, 1, 1, false, false, false, false, false, false, 0, 0);
    ret |= test_gemm_cuda_case("dynamic no C", 37, 53, 29, false, false, false, false, false, false, 0, -1);
    ret |= test_gemm_cuda_case("dynamic N vector precedence", 9, 9, 5, true, false, false, true, true, true, 0, 5);
    ret |= test_gemm_cuda_case("dynamic full C", 31, 47, 19, true, true, true, true, true, true, 0, 3);
    ret |= test_gemm_cuda_case("constant A, M vector", 17, 65, 33, true, false, false, false, false, true, 1, 1);
    ret |= test_gemm_cuda_case("constant A/B, Mx1 C", 33, 19, 25, false, true, true, false, false, false, 3, 2);
    ret |= test_gemm_cuda_case("constant A/C, scalar", 9, 15, 7, false, false, true, true, false, true, 5, 0);
    ret |= test_gemm_cuda_case("constant C absent", 13, 21, 11, false, true, false, true, true, true, 4, -1);
    ret |= test_gemm_cuda_case("constant B/C absent", 7, 21, 3, true, false, true, false, true, false, 6, -1);
    ret |= test_gemm_cuda_case("dynamic zero beta", 25, 15, 33, false, true, false, false, false, false, 0, 4, 0.5f, 0.f);
    ret |= test_gemm_cuda_case("constant full C, transposed", 9, 17, 5, false, true, true, true, false, false, 6, 3);
    ret |= test_gemm_cuda_case("cuBLAS no C, padded transposed", 67, 73, 65, true, false, true, true, true, true, 0, -1);
    ret |= test_gemm_cuda_case("cuBLAS full C, padded transposed", 19, 23, 65, true, true, true, true, true, true, 0, 3);
    if (ret == 0)
        ret = test_gemm_cuda_errors();
    return ret;
}
#endif // NCNN_CUDA

int main()
{
    SRAND(7767517);

    return 0
#if NCNN_VALIDATION
           || test_gemm_load_param()
#endif // NCNN_VALIDATION
#if NCNN_CUDA
           || test_gemm_cuda()
#endif
           ;
}
