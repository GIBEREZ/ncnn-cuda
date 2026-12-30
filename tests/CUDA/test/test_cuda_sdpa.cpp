// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "command.h"
#include "gpu.h"
#include "layer_case.h"
#include "layer/cuda/sdpa_cuda.h"

#include <algorithm>
#include <cstdio>
#include <memory>

namespace test_cuda_sdpa {

using namespace cuda_test;

extern const char layer[] = "SDPA";

static int test_cuda_sdpa(int heads, int kv_heads, int tokens, int past, int width = 32)
{
    ncnn::ParamDict pd;
    pd.set(5, 1);
    pd.set(7, 1);
    pd.set(18, current_precision() == Precision::int8 ? 2 : 0);
    std::vector<ncnn::Mat> inputs(6);
    inputs[0] = RandomMat(width, tokens, heads);
    inputs[1] = RandomMat(width, tokens, kv_heads);
    inputs[2] = RandomMat(width, tokens, kv_heads);

    ncnn::Mat mask(past + tokens, tokens);
    for (int i = 0; i < tokens; ++i)
    {
        float* row = mask.row(i);
        for (int j = 0; j < mask.w; ++j)
            row[j] = j <= past + i ? 0.f : -10000.f;
    }
    inputs[3] = mask;
    if (past > 0)
    {
        inputs[4] = RandomMat(width, past, kv_heads);
        inputs[5] = RandomMat(width, past, kv_heads);
    }
    if (test_layer(layer, pd, {}, inputs, 3, "heads=%d kv_heads=%d tokens=%d past=%d",
                   heads, kv_heads, tokens, past))
        return 1;
    const std::string_view algorithm = ncnn::sdpa_cuda_last_algorithm();
    std::printf("SDPA %s cache D=%d H=%d G=%d Q=%d past=%d algorithm=%s\n",
                precision_name(current_precision()), width, heads, kv_heads, tokens, past, algorithm.data());
    return (current_precision() == Precision::int8) != (algorithm.substr(0, 12) == "dynamic_int8");
}

static int test_cuda_sdpa_prefill()
{
    return 0
           || test_cuda_sdpa(2, 2, 7, 0)
           || test_cuda_sdpa(4, 2, 17, 0);
}

static int test_cuda_sdpa_decode()
{
    return 0
           || test_cuda_sdpa(4, 2, 1, 7)
           || test_cuda_sdpa(4, 1, 1, 17);
}

static int test_cuda_sdpa_chunk()
{
    return 0
           || test_cuda_sdpa(4, 2, 5, 9);
}

static int test_sdpa_cross(int width, int channels, int heads, int groups, int queries, int length, int mask_type, float scale = 0.f)
{
    ncnn::ParamDict pd;
    pd.set(5, mask_type != 0);
    pd.set(6, scale);
    pd.set(18, current_precision() == Precision::int8 ? 2 : 0);
    std::vector<ncnn::Mat> inputs = {RandomMat(width, queries, heads), RandomMat(width, length, groups),
                                     RandomMat(channels, length, groups)};
    if (mask_type)
        inputs.push_back(mask_type == 1 ? RandomMat(length, queries) : RandomMat(length, queries, mask_type == 2 ? 1 : heads));
    if (test_layer(layer, pd, {}, inputs, 1, "cross mask=%d scale=%g", mask_type, scale))
        return 1;
    const std::string_view algorithm = ncnn::sdpa_cuda_last_algorithm();
    std::printf("SDPA %s QK=%d V=%d H=%d G=%d Q=%d KV=%d mask=%d algorithm=%s\n",
                precision_name(current_precision()), width, channels, heads, groups, queries, length, mask_type, algorithm.data());
    if (current_precision() == Precision::int8)
    {
        const bool fused = width <= 256 && (length <= 256 || (length <= 1024 && queries * heads >= 128));
        return algorithm != (fused ? "dynamic_int8_fused" : "dynamic_int8");
    }
    if (current_precision() == Precision::fp32 && width == channels && (width == 64 || width == 128) && queries > 1)
    {
        const bool short_rows = length <= 512 && (mask_type || (queries <= 128 && length <= 128));
        return (algorithm == "short_fp32") != short_rows;
    }
    return algorithm.empty() || algorithm == "none" || algorithm.substr(0, 12) == "dynamic_int8";
}

static int test_sdpa_int8_boundaries()
{
    if (current_precision() != Precision::int8)
        return 0;

    // Exact half-integer ties in both directions and a zero query row.
    // For head 1 both K and V are zero, exercising unit scales.
    ncnn::ParamDict pd;
    pd.set(18, 2);
    std::vector<ncnn::Mat> inputs = {ncnn::Mat(5, 2, 2), ncnn::Mat(5, 3, 2), ncnn::Mat(3, 3, 2)};
    for (ncnn::Mat& input : inputs)
        input.fill(0.f);
    float* q = inputs[0].channel(0);
    q[0] = 127.f;
    q[1] = 0.5f;
    q[2] = -0.5f;
    float* k = inputs[1].channel(0);
    k[1] = 1.f;
    k[7] = 1.f;
    k[13] = -127.f;
    float* v = inputs[2].channel(0);
    v[0] = 0.5f;
    v[4] = -0.5f;
    v[8] = 127.f;
    if (test_layer(layer, pd, {}, inputs, 1, "dynamic INT8 ties and zero scales"))
        return 1;

    // No mask slot is present before the two past tensors. The largest
    // magnitudes may occur in either the prefix or the appended rows.
    pd.set(7, 1);
    inputs = {RandomMat(27, 5, 6), RandomMat(27, 3, 2), RandomMat(23, 3, 2),
              RandomMat(27, 13, 2), RandomMat(23, 13, 2)};
    inputs[3].channel(0)[3] = -13.f;
    inputs[2].channel(1)[5] = 11.f;
    return test_layer(layer, pd, {}, inputs, 3, "unmasked unequal Q/K lengths and cache scales");
}

static int test_sdpa_int8_wider_key()
{
    // Upstream tests/test_sdpa.cpp uses a physical K row wider than Q.
    ncnn::ParamDict pd;
    pd.set(5, 1);
    pd.set(6, 0.f);
    pd.set(18, 2);
    std::vector<ncnn::Mat> inputs = {RandomMat(48, 122, 12), RandomMat(64, 127, 2),
                                     RandomMat(64, 127, 2), RandomMat(127, 122)};
    return test_layer(layer, pd, {}, inputs, 1, "INT8 wider key, upstream mask=1 scale=0");
}

static int test_sdpa_int8_key_suffix(int width, int pitch, int length, bool masked)
{
    ncnn::ParamDict pd;
    pd.set(5, masked);
    pd.set(6, -0.4f);
    pd.set(18, 2);
    std::vector<ncnn::Mat> inputs = {RandomMat(width, 3, 6), RandomMat(pitch, length, 2), RandomMat(11, length, 2)};
    if (masked)
        inputs.push_back(RandomMat(length, 3, 6));

    // A suffix included in the group maximum would quantize the entire
    // valid K prefix to zero. A flat scan would also mix adjacent rows.
    ncnn::Mat compact(width, length, 2);
    for (int g = 0; g < inputs[1].c; g++)
    {
        for (int i = 0; i < length; i++)
        {
            float* key = inputs[1].channel(g).row(i);
            std::copy_n(key, width, compact.channel(g).row(i));
            for (int j = width; j < pitch; j++)
                key[j] = ((g + i + j) & 1 ? 1.f : -1.f) * (4096.f + i + j);
        }
    }
    if (test_layer(layer, pd, {}, inputs, 1, "INT8 wider key sentinel mask=%d scale=-0.4", masked))
        return 1;

    // Verify the physical-row interpretation independently of CUDA.
    std::vector<ncnn::Mat> dense = inputs;
    dense[1] = compact;
    std::unique_ptr<ncnn::Layer> cpu(ncnn::create_layer_naive(layer));
    ncnn::Option opt = fp32_options();
    opt.use_int8_inference = true;
    std::vector<ncnn::Mat> expected(1), actual(1);
    if (!cpu || cpu->load_param(pd) || cpu->forward(dense, expected, opt) || cpu->forward(inputs, actual, opt))
        return 1;
    const std::vector<ncnn::Mat> weights;
    const CaseOptions options{Precision::int8, Path::forward};
    const LayerCase c{layer, Precision::int8, pd, weights, inputs, expected, options};
    if (!matches(actual[0], expected[0], c, nullptr, true))
        return 1;
    std::printf("SDPA INT8 K width=%d pitch=%d group step=%zu length=%d compact CPU output identical algorithm=%s\n",
                width, pitch, inputs[1].cstep, length, ncnn::sdpa_cuda_last_algorithm());
    return 0;
}

struct StreamCase
{
    explicit StreamCase(const ncnn::CudaDevice* device)
        : cmd(device), inputs(6), outputs(3), host(6), expected(3), actual(3)
    {
    }

    ncnn::CudaCompute cmd;
    cudaStream_t stream = nullptr;
    ncnn::Option opt = fp32_options();
    std::vector<ncnn::CudaMat> inputs, outputs;
    std::vector<ncnn::Mat> host, expected, actual;
};

static int check_sdpa_width_guards(const ncnn::CudaDevice* device, StreamCase& r, bool quantized)
{
    // Narrow one view at a time within its allocation. Only uncached
    // dynamic INT8 accepts a K row wider than the logical dot product.
    std::unique_ptr<ncnn::Layer> gpu(ncnn::create_layer_cuda(layer));
    if (!gpu)
        return 1;
    gpu->cudadev = device;
    for (int cache = 0; cache <= 1; cache++)
    {
        ncnn::ParamDict pd;
        pd.set(7, cache);
        pd.set(18, quantized ? 2 : 0);
        if (gpu->load_param(pd))
            return 1;
        std::vector<ncnn::CudaMat> inputs(r.inputs.begin(), r.inputs.begin() + 3);
        if (cache)
            inputs.resize(5);
        std::vector<ncnn::CudaMat> outputs(cache ? 3 : 1);
        inputs[1].w--;
        if (gpu->forward(inputs, outputs, r.cmd, r.opt) != -1)
            return 1;
        if (cache || !quantized)
        {
            inputs[1].w++;
            inputs[0].w--;
            if (gpu->forward(inputs, outputs, r.cmd, r.opt) != -1)
                return 1;
        }
    }
    return 0;
}

static int check_sdpa_streams(Precision precision)
{
    int index = -1;
    if (cudaGetDevice(&index) != cudaSuccess)
        return 1;
    const ncnn::CudaDevice* device = ncnn::get_gpu_device_cuda(index);
    std::unique_ptr<ncnn::Layer> cpu(ncnn::create_layer_naive(layer));
    std::unique_ptr<ncnn::Layer> gpu(ncnn::create_layer_cuda(layer));
    if (!device || !device->is_valid() || !cpu || !gpu)
        return 1;

    const bool quantized = precision == Precision::int8;
    const bool narrow = precision == Precision::fp16 || precision == Precision::bf16;
    ncnn::ParamDict pd;
    pd.set(5, 1);
    pd.set(7, 1);
    pd.set(18, quantized ? 2 : 0);
    gpu->cudadev = device;
    if (cpu->load_param(pd) || gpu->load_param(pd) || !gpu->support_cuda || gpu->support_inplace ||
        gpu->support_int8_storage != quantized || gpu->support_fp16_storage != !quantized || gpu->support_bf16_storage != !quantized)
        return 1;

    StreamCase runs[] = {StreamCase(device), StreamCase(device)};
    for (StreamCase& r : runs)
    {
        if (r.cmd.get_stream(r.stream) || !r.stream || r.stream == cudaStreamLegacy || r.stream == cudaStreamPerThread)
            return 1;
        r.opt.use_cuda = true;
        r.opt.cuda_device_index = index;
        r.opt.use_fp16_storage = precision == Precision::fp16;
        r.opt.use_bf16_storage = precision == Precision::bf16;
        r.opt.use_int8_inference = r.opt.use_int8_storage = r.opt.use_int8_arithmetic = quantized;
        r.opt.blob_cudaallocator = r.opt.workspace_cudaallocator = r.cmd.blob_allocator();
        if (!r.opt.blob_cudaallocator)
            return 1;
        const int past = &r == &runs[0] ? 8 : 254;
        const unsigned seed = past + 7;
        r.host = {make_input(ncnn::Mat(32, 3, 4), 1.f, 0.f, seed), make_input(ncnn::Mat(32, 3, 2), 1.f, 0.f, seed + 13),
                  make_input(ncnn::Mat(32, 3, 2), 1.f, 0.f, seed + 19), make_input(ncnn::Mat(past + 3, 3, 4), 0.5f, 0.f, seed + 23),
                  make_input(ncnn::Mat(32, past, 2), 1.f, 0.f, seed + 31), make_input(ncnn::Mat(32, past, 2), 1.f, 0.f, seed + 37)};
        std::vector<ncnn::Mat> oracle = r.host;
        std::vector<const ncnn::CudaMat*> bindings;
        for (size_t j = 0; j < r.inputs.size(); ++j)
        {
            if (narrow)
            {
                r.host[j] = encode(r.host[j], precision);
                oracle[j] = decode(r.host[j], precision);
            }
            r.cmd.record_clone(r.host[j], r.inputs[j], r.opt);
            if (r.inputs[j].empty())
                return 1;
            bindings.push_back(&r.inputs[j]);
        }
        ncnn::Option cpu_opt = fp32_options();
        cpu_opt.use_int8_inference = quantized;
        if (cpu->forward(oracle, r.expected, cpu_opt) || r.cmd.submit_and_wait())
            return 1;
        if (&r == &runs[0])
        {
            if (check_sdpa_width_guards(device, r, quantized))
                return 1;
            std::printf("SDPA %s rejected invalid K widths with and without cache\n", precision_name(precision));
        }
        if (narrow)
            for (ncnn::Mat& m : r.expected)
                m = encode(m, precision);

        if (quantized)
        {
            ncnn::Option disabled = r.opt;
            disabled.use_int8_inference = false;
            if (gpu->forward(r.inputs, r.outputs, r.cmd, disabled) == 0)
                return 1;
        }

        // Capture each complete forward in a private command workspace.
        // Replay after clearing its outputs so a missing submission cannot
        // pass by reusing the previous contents of the cache.
        if (r.cmd.record_graph(bindings.data(), bindings.size(), 1u << 20, [&](cudaStream_t stream) {
                return stream != r.stream ? -1 : gpu->forward(r.inputs, r.outputs, r.cmd, r.opt);
            }) || !r.cmd.graph_workspace_used())
            return 1;
        for (const ncnn::CudaMat& out : r.outputs)
            if (out.empty() || cudaMemsetAsync(out.gpu_data, 0, out.alloc_bytes, r.stream) != cudaSuccess)
                return 1;
    }

    if (runs[0].stream == runs[1].stream || runs[0].outputs[0].gpu_data == runs[1].outputs[0].gpu_data)
        return 1;
    for (StreamCase& r : runs)
        if (r.cmd.replay_graph())
            return 1;
    for (StreamCase& r : runs)
        for (size_t j = 0; j < r.outputs.size(); ++j)
            r.cmd.record_clone(r.outputs[j], r.actual[j], r.opt);
    for (StreamCase& r : runs)
    {
        if (r.cmd.submit_and_wait())
            return 1;
        const std::vector<ncnn::Mat> weights;
        const CaseOptions options{precision, Path::forward};
        const LayerCase c{layer, precision, pd, weights, r.host, r.expected, options};
        for (size_t j = 0; j < r.outputs.size(); ++j)
            if (!matches(r.actual[j], r.expected[j], c, nullptr, j != 0))
                return 1;
    }
    std::printf("SDPA %s captured streams %p and %p verified attention and both caches\n",
                precision_name(precision), (void*)runs[0].stream, (void*)runs[1].stream);
    return 0;
}

int run()
{
    int failed = 0;
    failed |= test_cuda_sdpa_prefill();
    failed |= test_cuda_sdpa_decode();
    failed |= test_cuda_sdpa_chunk();
    failed |= test_check("SDPA command graph replay on two streams", check_sdpa_streams);
    failed |= test_sdpa_cross(1, 1, 1, 1, 1, 1, 0);
    failed |= test_sdpa_cross(27, 23, 15, 3, 5, 37, 3, -0.4f);
    failed |= test_sdpa_cross(26, 18, 8, 2, 64, 61, 1);
    failed |= test_sdpa_cross(64, 64, 8, 2, 128, 128, 0);
    failed |= test_sdpa_cross(80, 96, 14, 2, 1, 521, 2);
    failed |= test_sdpa_cross(128, 128, 8, 2, 1, 2049, 3);
    failed |= test_sdpa_cross(128, 128, 8, 2, 33, 161, 1, 0.0883883f);
    failed |= test_sdpa_cross(192, 128, 4, 4, 32, 64, 0);
    failed |= test_sdpa_cross(256, 192, 4, 2, 16, 128, 0);
    failed |= test_sdpa_cross(128, 128, 8, 2, 1, 256, 0);
    failed |= test_sdpa_cross(128, 128, 8, 2, 1, 257, 0);
    failed |= test_sdpa_cross(64, 64, 4, 2, 32, 1024, 1);
    failed |= test_sdpa_cross(64, 64, 4, 2, 32, 1025, 1);
    failed |= test_sdpa_cross(257, 35, 2, 1, 1, 33, 0);
    failed |= test_cuda_sdpa(32, 8, 1, 2047, 128);
    failed |= test_sdpa_cross(128, 128, 32, 8, 1, 8192, 0);
    failed |= test_sdpa_int8_boundaries();
    failed |= test_sdpa_cross(128, 128, 4, 2, 128, 128, 0);
    failed |= test_sdpa_cross(128, 128, 4, 2, 129, 129, 0);
    failed |= test_sdpa_cross(64, 64, 4, 2, 17, 512, 3);
    failed |= test_sdpa_cross(64, 64, 4, 2, 17, 513, 3);
    failed |= test_sdpa_cross(256, 96, 4, 2, 32, 65, 1);
    failed |= test_sdpa_cross(128, 128, 4, 2, 32, 257, 1);
    if (current_precision() == Precision::int8)
    {
        failed |= test_sdpa_int8_wider_key();
        failed |= test_sdpa_int8_key_suffix(7, 13, 5, true);
        failed |= test_sdpa_int8_key_suffix(33, 41, 257, false);
    }
    return failed;
}

} // namespace test_cuda_sdpa
#endif // NCNN_CUDA
