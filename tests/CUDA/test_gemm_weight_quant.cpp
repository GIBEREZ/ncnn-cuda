// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "platform.h"
#if NCNN_CUDA
#include <cuda_fp16.h>
#endif

#include "command.h"
#include "datareader.h"
#include "layer.h"
#include "layer_type.h"

#include <memory>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

#if NCNN_CUDA
#if NCNN_WEIGHT_QUANT

static int set_w4a8(bool enable)
{
#if defined(_WIN32)
    return _putenv_s("NCNN_CUDA_GEMM_W4A8", enable ? "1" : "");
#else
    return enable ? setenv("NCNN_CUDA_GEMM_W4A8", "1", 1) : unsetenv("NCNN_CUDA_GEMM_W4A8");
#endif
}

template<typename T>
static void append(std::vector<unsigned char>& bin, T value)
{
    const unsigned char* p = (const unsigned char*)&value;
    bin.insert(bin.end(), p, p + sizeof(T));
}

static int test_gemm_weight_quant(int term, int precision, bool int8, bool alternate, bool force_fp32, bool tiled = false)
{
    const int M = tiled ? 8 : 2;
    const int N = tiled ? 1024 : 3;
    const bool channel = term == 901 || term == 902;
    const bool smooth = term % 100 / 10 == 1;
    const int bits = term >= 900 ? 8 : term / 100;
    const bool rotate = alternate && channel;
    const bool w4a8 = alternate && bits == 4;
    const int block = channel ? 4 : 32 << (term % 10);
    const int K = channel ? 4 : (term == 900 || tiled) ? block * 2 : block + 3;
    const int groups = channel ? 1 : 2;
    const int row_bytes = (K * bits + 7) / 8;

    // Native .bin order. Only the end of B is padded, even with an odd row stride.
    // B[0] contains [0,-2,3] then [0,-5,2]. B[1] negates it and B[2] is zero.
    std::vector<unsigned char> bin((N * row_bytes + 3) & ~3, 0);
    const unsigned mask = (1u << bits) - 1;
    for (int j = 0; j < 2; j++)
    {
        for (int g = 0; g < groups; g++)
        {
            const int sign = j == 0 ? 1 : -1;
            const unsigned q1 = (sign * (g == 0 ? -2 : -5)) & mask;
            const unsigned q2 = (sign * (g == 0 ? 3 : 2)) & mask;
            const unsigned packed = (q1 << bits) | (q2 << (2 * bits));
            for (int b = 0; b < (3 * bits + 7) / 8; b++)
                bin[j * row_bytes + g * block * bits / 8 + b] = (unsigned char)(packed >> (8 * b));
        }
    }

    const bool has_bias = int8 || alternate;
    const float bias[3] = {0.125f, 0.25f, -0.25f};
    if (has_bias)
    {
        append(bin, 0u); // tagged FP32 C
        for (int j = 0; j < N; j++)
            append(bin, bias[j % 3]);
    }
    for (int j = 0; j < N; j++)
    {
        for (int g = 0; g < groups; g++)
        {
            const float descale = j >= 2 ? 0.f : (j + 1) * (g + 1) * 0.25f;
            if (term == 900)
                append(bin, ncnn::float32_to_float16(descale));
            else if (channel)
                append(bin, descale);
            else
                append(bin, j >= 2 ? 1.f : 1.f / descale);
        }
    }
    if (smooth)
    {
        for (int k = 0; k < K; k++)
            append(bin, k % block == 0 ? 1.f : 3.f);
    }

    ncnn::ParamDict pd;
    pd.set(0, 0.5f);
    pd.set(1, 2.f);
    pd.set(3, 1);
    pd.set(5, 1);
    pd.set(6, 1);
    pd.set(8, N);
    pd.set(9, K);
    pd.set(10, has_bias ? 4 : -1);
    pd.set(13, (int)force_fp32);
    pd.set(18, term);
    pd.set(23, rotate ? 4 : 0);

    ncnn::Option opt;
    opt.use_cuda = true;
    opt.use_packing_layout = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = precision == 1;
    opt.use_bf16_storage = precision == 2;
    opt.use_int8_inference = int8;
    std::unique_ptr<ncnn::Layer> op(ncnn::create_layer_cuda(ncnn::LayerType::Gemm));
    if (!op || set_w4a8(w4a8) || op->load_param(pd) || !op->support_cuda || !op->one_blob_only)
        return -1;
    if (w4a8 && set_w4a8(false)) // the choice belongs to the loaded layer
        return -1;

    const unsigned char* cursor = bin.data();
    if (precision == 0 && !has_bias)
    {
        ncnn::DataReaderFromMemory truncated(cursor, bin.size() - 1);
        if (op->load_model(ncnn::ModelBinFromDataReader(truncated)) == 0)
            return -1;
        cursor = bin.data();
    }
    ncnn::DataReaderFromMemory reader(cursor, bin.size());
    if (op->load_model(ncnn::ModelBinFromDataReader(reader)) || cursor != bin.data() + bin.size())
        return -1;
    if (op->create_pipeline(opt) || op->upload_model(opt))
        return -1;

    // The regular 4x4 rotation maps this first row back to [127, .5, -.5, 0].
    // The second block has half the amplitude. The second row is all zero.
    const float plain[4] = {127.f, 0.5f, -0.5f, 0.f};
    const float rotated[4] = {63.5f, 64.f, 63.f, -63.5f};
    const float factors[8] = {1.f, 0.f, -1.f, 0.5f, 0.f, -0.5f, 1.f, -1.f};
    ncnn::Mat a(K, M, precision ? (size_t)2u : (size_t)4u);
    if (a.empty())
        return -1;
    for (int i = 0; i < M * K; i++)
    {
        const int k = i % K % block;
        const float x = k >= 4 ? 0.f : factors[i / K] * (rotate ? rotated[k] : plain[k]) / (i % K / block + 1);
        if (precision == 0)
            a[i] = x;
        else
            ((unsigned short*)a.data)[i] = precision == 1 ? ncnn::float32_to_float16(x) : ncnn::float32_to_bfloat16(x);
    }

    ncnn::CudaMat input(a);
    ncnn::CudaMat output;
    ncnn::CudaCompute cmd(0);
    ncnn::Mat result;
    if (input.empty() || op->forward(input, output, opt) || cmd.Download_Device(output, result) || op->destroy_pipeline(opt))
        return -1;
    if (result.dims != 2 || result.w != N || result.h != M || result.elemsize != (force_fp32 ? 4u : a.elemsize))
        return -1;

    // The half-way values round away from zero. All expected outputs are
    // exactly representable in all three formats, including the signed tails.
    const bool quantize = (bits == 8 && term < 900) || (int8 && (term == 900 || term == 902 || w4a8));
    const float unit = quantize ? (smooth ? 2.f : 1.f) : (smooth ? 1.5f : 0.5f);
    const float dot = (channel ? 5.f : 12.f) * unit;
    const float product[2] = {-dot * 0.125f, dot * 0.25f};
    for (int i = 0; i < N * M; i++)
    {
        float actual;
        if (result.elemsize == 4u)
            actual = result[i];
        else
        {
            const unsigned short v = ((const unsigned short*)result.data)[i];
            actual = precision == 1 ? ncnn::float16_to_float32(v) : ncnn::bfloat16_to_float32(v);
        }
        const int j = i % N;
        const float expected = (j < 2 ? factors[i / N] * product[j] : 0.f) + (has_bias ? bias[j % 3] : 0.f);
        if (actual != expected)
        {
            fprintf(stderr, "Gemm index=%d actual=%g expected=%g\n", i, actual, expected);
            return -1;
        }
    }
    if (!tiled && precision == 0 && !has_bias)
    {
        // Changing the K dimension must invalidate a previously loaded B.
        pd.set(9, K * 2);
        if (op->load_param(pd) || op->create_pipeline(opt) == 0)
            return -1;
    }
    return 0;
}

struct W4A8Case
{
    int M, N, K;
    int broadcast;
    bool transA, trans_output, output_N1M, force_fp32;
};

static int test_gemm_w4a8(const W4A8Case& t, int term, bool bf16)
{
    const int M = t.M;
    const int N = t.N;
    const int K = t.K;
    const int block = 32 << (term % 10);
    const int groups = (K + block - 1) / block;
    const bool smooth = term >= 410;
    const int width = t.transA ? M : K;
    const int height = t.transA ? K : M;
    ncnn::Mat a(width, height);
    ncnn::Mat narrow(width, height, (size_t)2u);
    ncnn::Mat b(K, N, (size_t)1u);
    ncnn::Mat packed((K + 1) / 2, N, (size_t)1u);
    ncnn::Mat scales(groups, N);
    ncnn::Mat input_scales(K);
    if (a.empty() || narrow.empty() || b.empty() || packed.empty() || scales.empty() || input_scales.empty())
        return -1;

    // Vary the quantization scale across both rows and K groups. Dyadic
    // factors make bias addition exact even when CPU and CUDA reorder it.
    unsigned seed = 1759;
    for (int k = 0; k < K; k++)
        input_scales[k] = smooth ? (k % 3 ? 0.5f : 2.f) : 1.f;
    for (int i = 0; i < M; i++)
    {
        for (int k = 0; k < K; k++)
        {
            seed = seed * 1664525u + 1013904223u;
            const int g = k / block;
            const float factor = (i + g * 5) % 17 == 3 ? 0.f : (1 << ((i + g) % 3)) / 64.f;
            const float v = k % block == 0 ? 127.f : k % block == 1 ? -0.5f : (float)((int)(seed >> 25) * 2 - 127);
            const int index = t.transA ? k * M + i : i * K + k;
            a[index] = v * factor / input_scales[k];
            ((unsigned short*)narrow.data)[index] = bf16 ? ncnn::float32_to_bfloat16(a[index]) : ncnn::float32_to_float16(a[index]);
        }
    }
    for (int j = 0; j < N; j++)
    {
        unsigned char* row = packed.row<unsigned char>(j);
        for (int k = 0; k < K; k++)
        {
            seed = seed * 1664525u + 1013904223u;
            const int q = (int)(seed >> 28) - 8;
            b.row<signed char>(j)[k] = (signed char)q;
            if (k % 2)
                row[k / 2] |= (unsigned char)((q & 15) << 4);
            else
                row[k / 2] = (unsigned char)(q & 15);
        }
        for (int g = 0; g < groups; g++)
        {
            // Odd divisors distinguish FP32 division from reciprocal multiplication.
            const int e = (j + 2 * g) % 3;
            scales.row(j)[g] = t.broadcast < 0 && t.force_fp32 ? (float)(3 + 2 * e) : (float)(1 << e);
        }
    }

    std::vector<ncnn::Mat> weights(1, b);
    if (t.broadcast != -1)
    {
        const int count = t.broadcast == 0 ? 1 : t.broadcast == 3 ? M * N : t.broadcast == 4 ? N : M;
        ncnn::Mat bias(count);
        if (bias.empty())
            return -1;
        for (int i = 0; i < count; i++)
            bias[i] = (i % 31 - 15) / 16.f;
        weights.push_back(bias);
    }
    weights.push_back(scales);
    if (smooth)
        weights.push_back(input_scales);

    ncnn::ParamDict pd;
    pd.set(0, -0.5f);
    pd.set(1, 0.5f);
    pd.set(2, (int)t.transA);
    pd.set(3, 1);
    pd.set(5, 1);
    pd.set(6, 1);
    pd.set(7, M);
    pd.set(8, N);
    pd.set(9, K);
    pd.set(10, t.broadcast);
    pd.set(11, (int)t.output_N1M);
    pd.set(13, (int)t.force_fp32);
    pd.set(14, (int)t.trans_output);

    // Native CPU W4 uses floating activations. Give its W8 sibling the
    // original signed codes and identical scales to get an independent
    // reference for dynamic A quantization and per-group INT32 dots.
    pd.set(18, term + 400);
    ncnn::Option opt;
    opt.num_threads = 2;
    opt.use_packing_layout = false;
    opt.use_fp16_storage = false;
    opt.use_bf16_storage = false;
    opt.use_int8_inference = true;
    ncnn::Mat expected;
    std::unique_ptr<ncnn::Layer> cpu(ncnn::create_layer_naive(ncnn::LayerType::Gemm));
    if (!cpu || cpu->load_param(pd) || cpu->load_model(ncnn::ModelBinFromMatArray(weights.data()))
        || cpu->create_pipeline(opt) || cpu->forward(a, expected, opt) || cpu->destroy_pipeline(opt) || expected.empty())
        return -1;

    pd.set(18, term);
    weights[0] = packed;
    opt.use_cuda = true;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = !bf16;
    opt.use_bf16_storage = bf16;
    std::unique_ptr<ncnn::Layer> op(ncnn::create_layer_cuda(ncnn::LayerType::Gemm));
    if (!op || set_w4a8(true) || op->load_param(pd) || set_w4a8(false) || !op->support_cuda
        || op->load_model(ncnn::ModelBinFromMatArray(weights.data())) || op->create_pipeline(opt) || op->upload_model(opt))
        return -1;

    ncnn::CudaMat input(narrow);
    ncnn::CudaMat output;
    ncnn::CudaCompute cmd(0);
    ncnn::Mat result;
    if (input.empty() || op->forward(input, output, opt) || cmd.Download_Device(output, result) || op->destroy_pipeline(opt))
        return -1;
    if (result.empty() || result.dims != expected.dims || result.w != expected.w || result.h != expected.h
        || result.c != expected.c || result.elempack != 1 || result.elemsize != (t.force_fp32 ? 4u : 2u))
        return -1;

    for (int i = 0; i < M * N; i++)
    {
        const int row = i / result.w;
        const int col = i % result.w;
        const size_t src = t.output_N1M ? row * expected.cstep + col : i;
        const size_t dst = t.output_N1M ? row * result.cstep + col : i;
        const float ref = ((const float*)expected.data)[src];
        if (t.force_fp32 ? ((const float*)result.data)[dst] != ref
                         : ((const unsigned short*)result.data)[dst] != (bf16 ? ncnn::float32_to_bfloat16(ref) : __half_as_ushort(__float2half_rn(ref))))
        {
            fprintf(stderr, "Gemm W4A8 row=%d col=%d CPU=%g\n", row, col, ref);
            return -1;
        }
    }
    return 0;
}

int main()
{
    const int terms[] = {400, 401, 402, 410, 411, 412, 600, 601, 602, 610, 611, 612, 800, 801, 802, 810, 811, 812, 900, 901, 902};
    for (int term : terms)
    {
        for (int precision = 0; precision < 3; precision++)
        {
            for (int mode = 0; mode < 4; mode++)
            {
                if (test_gemm_weight_quant(term, precision, mode % 2 != 0, mode >= 2, mode == 2))
                {
                    fprintf(stderr, "Gemm failed term=%d precision=%d mode=%d\n", term, precision, mode);
                    return 1;
                }
            }
            // Aligned K exercises packed integer loads and both four-row tiles.
            if (test_gemm_weight_quant(term, precision, true, false, false, true)
                || (term / 100 == 4 && test_gemm_weight_quant(term, precision, true, true, false, true)))
            {
                fprintf(stderr, "Gemm tiled failed term=%d precision=%d\n", term, precision);
                return 1;
            }
        }
    }

    const W4A8Case cases[] = {
        // Small products, four-row groups with 1/2/3 trailing rows, then
        // larger dense tiles. Include partial columns and a final odd K.
        {1, 13, 35, -1, false, false, false, false},
        {3, 31, 65, 0, true, true, true, false},
        {9, 1024, 256, 1, false, false, false, true},
        {10, 1025, 260, 2, true, false, true, false},
        {11, 1027, 259, 3, false, true, true, false},
        {65, 128, 256, -1, false, false, false, true},
        {65, 128, 257, -1, false, false, false, true},
        {128, 256, 256, -1, false, false, false, false},
        {129, 128, 256, -1, false, false, false, false},
        {130, 128, 256, 4, true, true, false, true},
        {131, 144, 256, 3, false, true, true, false},
        {130, 129, 256, 4, true, true, false, true},
        {131, 135, 256, 3, false, true, true, false},
        {133, 131, 259, -1, false, false, false, false}
    };
    for (int term : terms)
    {
        if (term / 100 != 4)
            continue;
        for (int precision = 1; precision <= 2; precision++)
        {
            for (const W4A8Case& t : cases)
            {
                if (test_gemm_w4a8(t, term, precision == 2))
                {
                    fprintf(stderr, "Gemm W4A8 failed term=%d precision=%d M=%d N=%d K=%d bias=%d\n", term, precision, t.M, t.N, t.K, t.broadcast);
                    return 1;
                }
            }
        }
    }
    return 0;
}

#endif // NCNN_WEIGHT_QUANT
#endif // NCNN_CUDA
