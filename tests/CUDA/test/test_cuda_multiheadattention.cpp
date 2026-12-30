// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "case_pipeline.h"
#include "command.h"
#include "gpu.h"

#include <cmath>
#include <cstdio>

namespace test_cuda_multiheadattention {

using namespace cuda_test;

extern const char layer[] = "MultiHeadAttention";

static int test_cuda_multiheadattention(int width, int heads, int queries, int keys, int mask)
{
    ncnn::ParamDict pd;
    pd.set(0, width);
    pd.set(1, heads);
    pd.set(2, width * width);
    pd.set(3, width);
    pd.set(4, width);
    pd.set(5, mask);

    std::vector<ncnn::Mat> weights;
    for (unsigned i = 0; i < 4; ++i)
    {
        weights.push_back(make_input(ncnn::Mat(width * width), 0.03125f, 0.f, i * 19));
        weights.push_back(make_input(ncnn::Mat(width), 0.0625f, 0.f, i * 13));
    }
    std::vector<ncnn::Mat> inputs = {RandomMat(width, queries), RandomMat(width, keys), RandomMat(width, keys)};
    if (mask) inputs.push_back(RandomMat(keys, queries));
    return test_layer(layer, pd, weights, inputs, 1, "heads=%d mask=%d", heads, mask);
}

static int test_cuda_multiheadattention_attention_mask()
{
    return 0
           || test_cuda_multiheadattention(16, 2, 7, 7, 0)
           || test_cuda_multiheadattention(32, 4, 5, 9, 1)
           || test_cuda_multiheadattention(64, 4, 1, 17, 1);
}

static int test_cache(int past, bool cross)
{
    ncnn::ParamDict pd;
    pd.set(0, 24);
    pd.set(1, 3);
    pd.set(2, 24 * 24);
    pd.set(5, 1);
    pd.set(7, 1);
    std::vector<ncnn::Mat> weights;
    for (unsigned i = 0; i < 4; ++i)
    {
        weights.push_back(make_input(ncnn::Mat(24 * 24), 0.03125f, 0.f, i * 19));
        weights.push_back(make_input(ncnn::Mat(24), 0.0625f, 0.f, i * 13));
    }
    std::vector<ncnn::Mat> inputs = {RandomMat(24, 3)};
    if (cross) inputs.push_back(RandomMat(24, 7));
    const int length = cross ? (past ? past : 7) : past + 3;
    inputs.push_back(RandomMat(length, 3, 3));
    inputs.push_back(past ? RandomMat(8, past, 3) : ncnn::Mat());
    inputs.push_back(past ? RandomMat(8, past, 3) : ncnn::Mat());
    return test_layer(layer, pd, weights, inputs, 3, "heads=3 cross=%d past=%d", cross, past);
}

// W4/W6 restart packing at the start of each row. Arbitrary byte patterns
// exercise both signs, the W6 byte crossings and unused bits in the last byte.
static std::vector<ncnn::Mat> quantized_weights(int term, int embed, int qdim, int kdim, int vdim)
{
    const int bits = term >= 400 ? term / 100 : 8;
    const int block = term >= 400 ? 32 << (term % 10) : 0;
    const bool smooth = term >= 400 && term % 100 / 10 == 1;
    const int depth[] = {qdim, kdim, vdim, embed};
    std::vector<ncnn::Mat> weights(smooth ? 16 : 12);
    for (int i = 0; i < 4; ++i)
    {
        const int rows = i == 3 ? qdim : embed;
        const int stride = (depth[i] * bits + 7) / 8;
        ncnn::Mat packed(stride * rows, (size_t)1u);
        unsigned char* data = packed;
        for (int j = 0; j < packed.w; ++j)
            data[j] = (unsigned char)(j * 101u + (j / stride) * 43u + i * 31u + j / 11);
        weights[2 * i] = packed;
        weights[2 * i + 1] = make_input(ncnn::Mat(rows), 0.0625f, 0.f, i * 7);
        const int count = block ? rows * ((depth[i] + block - 1) / block) : i == 3 ? 1 : rows;
        weights[8 + i] = make_input(ncnn::Mat(count), (float)(1 << bits), (float)(12 << bits), i * 13);
        if (smooth)
            weights[12 + i] = make_input(ncnn::Mat(depth[i]), 0.75f, 1.25f, i * 11);
    }
    return weights;
}

static int test_quantized(int term, int embed, int heads, int qdim, int kdim, int vdim, int rows, int keys,
                          int sources, int mask, int past, bool zero = false)
{
    ncnn::ParamDict pd;
    pd.set(0, embed);
    pd.set(1, heads);
    pd.set(2, embed * qdim);
    pd.set(3, kdim);
    pd.set(4, vdim);
    pd.set(5, mask ? 1 : 0);
    pd.set(6, 0.375f);
    pd.set(7, past >= 0 ? 1 : 0);
    pd.set(18, term);

    std::vector<ncnn::Mat> inputs = {RandomMat(qdim, rows)};
    if (sources > 1) inputs.push_back(RandomMat(kdim, keys));
    if (sources > 2) inputs.push_back(RandomMat(vdim, keys));
    if (zero)
    {
        for (auto& m : inputs) m.fill(0.f);
    }
    else if (qdim >= 4)
    {
        float* q = inputs.front();
        q[0] = 127.f / 32.f;
        q[1] = -127.f / 32.f;
        q[2] = 0.5f / 32.f;
        q[3] = -0.5f / 32.f;
    }
    const int length = sources == 1 ? rows + (past > 0 ? past : 0) : past > 0 ? past : keys;
    if (mask == 1) inputs.push_back(RandomMat(length, rows));
    if (mask == 2) inputs.push_back(RandomMat(length, rows, heads));
    if (mask == 3) inputs.push_back(RandomMat(length, rows, 1));
    if (past >= 0)
    {
        inputs.push_back(past ? RandomMat(embed / heads, past, heads) : ncnn::Mat());
        inputs.push_back(past ? RandomMat(embed / heads, past, heads) : ncnn::Mat());
    }
    auto weights = quantized_weights(term, embed, qdim, kdim, vdim);
    if (zero)
        for (int i = 1; i < 8; i += 2) weights[i].fill(0.f);
    return test_layer(layer, pd, weights, inputs, past >= 0 ? 3 : 1,
                      "term=%d embed=%d heads=%d sources=%d mask=%d past=%d zero=%d", term, embed, heads, sources, mask, past, zero);
}

static int test_quantized_models()
{
#if NCNN_INT8
    if (test_quantized(2, 1, 1, 1, 1, 1, 1, 1, 1, 0, -1, true)
        || test_quantized(2, 15, 3, 13, 17, 19, 7, 11, 3, 2, -1)
        || test_quantized(2, 32, 4, 16, 20, 20, 5, 17, 2, 1, -1)
        || test_quantized(2, 32, 4, 32, 32, 32, 4, 4, 1, 2, 0)
        || test_quantized(2, 21, 3, 21, 21, 21, 3, 3, 1, 3, 7)
        || test_quantized(2, 16, 2, 12, 11, 15, 1, 3, 3, 1, 13)
        || test_quantized(2, 24, 3, 19, 13, 13, 1, 4097, 2, 0, -1)
        || test_quantized(2, 128, 4, 128, 128, 128, 65, 73, 3, 1, -1))
        return 1;
#endif
#if NCNN_WEIGHT_QUANT
    for (int bits : {4, 6, 8})
    {
        for (int block = 0; block < 3; ++block)
        {
            const int term = bits * 100 + block;
            const int width = (32 << block) + 3;
            if (test_quantized(term, width + 1, 2, width, width - 1, width + 2, 5, 7, 3, 2, -1)
                || test_quantized(term + 10, width + 1, 2, width, width, width, 3, 3, 1, 1, 5))
                return 1;
        }
    }
    if (test_quantized(800, 32, 4, 32, 32, 32, 1, 1, 1, 0, 0, true)
        || test_quantized(810, 128, 4, 128, 128, 128, 65, 73, 3, 1, -1)
        || test_quantized(812, 64, 4, 64, 80, 80, 2, 5, 2, 3, 17))
        return 1;
#endif
    return 0;
}

// A local generator keeps the same finite, nonzero inputs and independent
// projection weights across token counts, precisions and benchmark repeats.
static ncnn::Mat prefill_data(ncnn::Mat m, unsigned seed, float amplitude)
{
    float* p = m;
    for (int i = 0; i < m.w * m.h; ++i)
    {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        p[i] = ((int)(seed >> 16) - 32768 + 0.5f) * (amplitude / 32768.f);
    }
    return m;
}

struct StreamRun
{
    explicit StreamRun(const ncnn::CudaDevice* device) : cmd(device) {}

    ncnn::CudaCompute cmd;
    cudaStream_t stream = nullptr;
    ncnn::Option opt = fp32_options();
    std::vector<ncnn::CudaMat> input, output;
    std::vector<ncnn::Mat> host, reference, actual;
};

static bool check_capture(ncnn::Layer& op, StreamRun& run, int term, int tokens)
{
    cudaGraph_t graph = nullptr;
    if (cudaStreamBeginCapture(run.stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess)
        return false;
    int ret;
    {
        std::vector<ncnn::CudaMat> out(tokens ? 1 : 3);
        ret = op.forward(run.input, out, run.cmd, run.opt);
    }
    const cudaError_t status = cudaStreamEndCapture(run.stream, &graph);
    if (!graph)
        return false;

    size_t count = 0;
    bool ok = !ret && status == cudaSuccess && cudaGraphGetNodes(graph, nullptr, &count) == cudaSuccess;
    std::vector<cudaGraphNode_t> nodes(count);
    ok = ok && cudaGraphGetNodes(graph, nodes.data(), &count) == cudaSuccess;
    int kernels = 0, copies = 0, fused_grids = 0;
    const bool fused = tokens >= 48 && tokens <= 288;
    for (auto node : nodes)
    {
        cudaGraphNodeType type;
        if (!ok || cudaGraphNodeGetType(node, &type) != cudaSuccess)
        {
            ok = false;
            break;
        }
        kernels += type == cudaGraphNodeTypeKernel;
        copies += type == cudaGraphNodeTypeMemcpy;
        if (fused && type == cudaGraphNodeTypeKernel)
        {
            cudaKernelNodeParams params = {};
            if (cudaGraphKernelNodeGetParams(node, &params) != cudaSuccess)
            {
                ok = false;
                break;
            }
            fused_grids += params.gridDim.x == (unsigned int)(tokens + 7) / 8 && params.gridDim.y == 12
                           && params.gridDim.z == 1 && params.blockDim.x == 128 && params.blockDim.y == 1
                           && params.blockDim.z == 1;
        }
    }
    if (cudaGraphDestroy(graph) != cudaSuccess)
        return false;
    std::printf("MultiHeadAttention term=%d tokens=%d stream=%p captured kernels=%d copies=%d\n",
                term, tokens, (void*)run.stream, kernels, copies);
    // Tiled prefill has a fused QKV projection and one output projection.
    // The dense path records both products and a separate softmax. cuBLAS
    // may split a single product into multiple kernels.
    if (fused)
        return ok && copies == 0 && kernels == 3 && fused_grids == 1;
    if (tokens)
        return ok && copies == 0 && (12 * tokens * tokens < 64 * 1024 ? kernels == 3 : kernels >= 5);
    // Four projections and one attention kernel. Classic INT8 additionally
    // quantizes Q/K/V and the context, plus the three projected tensors.
    return ok && copies == 2 && kernels == (term == 2 ? 12 : term == 810 ? 9 : 5);
}

static int check_streams(int term, int tokens = 0)
{
    int index;
    if (cudaGetDevice(&index) != cudaSuccess)
        return 1;
    const ncnn::CudaDevice* device = ncnn::get_gpu_device_cuda(index);
    Pipeline cpu{std::unique_ptr<ncnn::Layer>(ncnn::create_layer_naive(layer)), fp32_options()};
    Pipeline gpu{std::unique_ptr<ncnn::Layer>(ncnn::create_layer_cuda(layer)), fp32_options()};
    if (!device || !device->is_valid() || !cpu.op || !gpu.op)
        return 1;
    ncnn::ParamDict pd;
    const int embed = tokens ? 768 : 15;
    const int outputs = tokens ? 1 : 3;
    pd.set(0, embed);
    pd.set(1, tokens ? 12 : 3);
    pd.set(2, embed * embed);
    pd.set(5, tokens ? 0 : 1);
    pd.set(7, tokens ? 0 : 1);
    pd.set(18, term);
    gpu.op->cudadev = device;
    if (cpu.op->load_param(pd) || gpu.op->load_param(pd) || !gpu.op->support_cuda || gpu.op->support_inplace)
        return 1;

    std::vector<ncnn::Mat> weights;
    if (term)
        weights = quantized_weights(term, 15, 15, 15, 15);
    else if (tokens)
    {
        for (unsigned i = 0; i < 4; ++i)
        {
            weights.push_back(prefill_data(ncnn::Mat(embed * embed), 1931u + i * 31, 0.5f / sqrtf((float)embed)));
            weights.push_back(prefill_data(ncnn::Mat(embed), 217u + i * 13, 0.0625f));
        }
    }
    else
    {
        for (int i = 0; i < 4; ++i)
        {
            weights.push_back(make_input(ncnn::Mat(225), 0.03125f, 0.f, i * 19));
            weights.push_back(make_input(ncnn::Mat(15), 0.0625f, 0.f, i * 13));
        }
    }
    cpu.opt.use_int8_inference = term != 0;
    gpu.opt.use_cuda = true;
    gpu.opt.cuda_device_index = index;
    gpu.opt.use_int8_inference = gpu.opt.use_int8_storage = gpu.opt.use_int8_arithmetic = term != 0;
    if (!cpu.prepare(weights) || !gpu.prepare(weights))
        return 1;
    ncnn::CudaTransfer transfer(device);
    if (gpu.op->upload_model(transfer, gpu.opt) || transfer.submit_and_wait())
        return 1;

    StreamRun a(device), b(device);
    StreamRun* runs[] = {&a, &b};
    for (StreamRun* r : runs)
    {
        r->opt = gpu.opt;
        r->opt.blob_cudaallocator = r->opt.workspace_cudaallocator = r->cmd.blob_allocator();
        if (r->cmd.get_stream(r->stream) || !r->stream || r->stream == cudaStreamLegacy || r->stream == cudaStreamPerThread)
            return 1;
        if (tokens)
        {
            const ncnn::Mat x = prefill_data(ncnn::Mat(embed, tokens), r == &a ? 349u : 719u, 1.5f);
            r->host = {x, x, x};
        }
        else
            r->host = {RandomMat(15, 2), RandomMat(9, 2, 3), RandomMat(5, 7, 3), RandomMat(5, 7, 3)};
        r->reference.resize(outputs);
        if (cpu.op->forward(r->host, r->reference, cpu.opt))
            return 1;
        r->input.resize(r->host.size());
        if (tokens)
        {
            r->cmd.record_clone(r->host[0], r->input[0], r->opt);
            r->input[1] = r->input[2] = r->input[0];
            // Warm the per-command cuBLAS handle before graph capture.
            std::vector<ncnn::CudaMat> warmup(outputs);
            if (gpu.op->forward(r->input, warmup, r->cmd, r->opt))
                return 1;
        }
        else
        {
            for (int i = 0; i < 4; ++i)
                r->cmd.record_clone(r->host[i], r->input[i], r->opt);
        }
        if (r->cmd.submit_and_wait() || !check_capture(*gpu.op, *r, term, tokens))
            return 1;
    }
    if (a.stream == b.stream || a.input[0].gpu_data == b.input[0].gpu_data)
        return 1;

    // Queue both forwards and readbacks before waiting on either stream.
    for (StreamRun* r : runs)
    {
        r->output.resize(outputs);
        if (gpu.op->forward(r->input, r->output, r->cmd, r->opt))
            return 1;
    }
    for (StreamRun* r : runs)
    {
        r->actual.resize(outputs);
        for (int j = 0; j < outputs; ++j)
            r->cmd.record_clone(r->output[j], r->actual[j], r->opt);
    }
    for (StreamRun* r : runs)
    {
        if (r->cmd.submit_and_wait())
            return 1;
        const CaseOptions options{term ? Precision::int8 : Precision::fp32};
        const LayerCase c{layer, options.precision, pd, weights, r->host, r->reference, options};
        for (int j = 0; j < outputs; ++j)
            if (!matches(r->actual[j], r->reference[j], c))
                return 1;
    }
    return 0;
}

static int test_streams(Precision precision)
{
    if (precision == Precision::fp32)
        return check_streams(0);
#if NCNN_INT8
    if (precision == Precision::int8 && check_streams(2))
        return 1;
#endif
#if NCNN_WEIGHT_QUANT
    if (precision == Precision::int8 && check_streams(810))
        return 1;
#endif
    return 0;
}

static int test_prefill_streams(Precision precision)
{
    if (precision != Precision::fp32)
        return 0;
    // Check both ends of the fused range and each tile-count boundary.
    return check_streams(0, 47) || check_streams(0, 48) || check_streams(0, 73)
           || check_streams(0, 74) || check_streams(0, 96) || check_streams(0, 97)
           || check_streams(0, 145) || check_streams(0, 160) || check_streams(0, 161)
           || check_streams(0, 224) || check_streams(0, 225) || check_streams(0, 288)
           || check_streams(0, 289);
}

struct Prefill
{
    int width;
    int heads;
    int queries;
    int keys;
    int sources;
    int mask;
};

static int prefill_case(const Prefill& c)
{
    const int embed = c.width * c.heads;
    ncnn::ParamDict pd;
    pd.set(0, embed);
    pd.set(1, c.heads);
    pd.set(2, embed * embed);
    pd.set(5, c.mask ? 1 : 0);

    std::vector<ncnn::Mat> weights;
    for (unsigned i = 0; i < 4; ++i)
    {
        weights.push_back(prefill_data(ncnn::Mat(embed * embed), 1931u + i * 31, 0.5f / sqrtf((float)embed)));
        weights.push_back(prefill_data(ncnn::Mat(embed), 217u + i * 13, 0.0625f));
    }
    const ncnn::Mat q = prefill_data(ncnn::Mat(embed, c.queries), 349u, 1.5f);
    std::vector<ncnn::Mat> inputs = {q};
    if (c.sources == 3 && c.queries == c.keys)
    {
        inputs.push_back(q);
        inputs.push_back(q);
    }
    else
    {
        if (c.sources >= 2) inputs.push_back(prefill_data(ncnn::Mat(embed, c.keys), 773u, 1.5f));
        if (c.sources == 3) inputs.push_back(prefill_data(ncnn::Mat(embed, c.keys), 997u, 1.5f));
    }
    if (c.mask >= 2)
    {
        ncnn::Mat mask(c.keys, c.queries, c.mask == 2 ? c.heads : 1);
        for (int h = 0; h < mask.c; ++h)
            prefill_data(mask.channel(h), 223u + h * 31u, 0.5f);
        inputs.push_back(mask);
    }
    else if (c.mask)
        inputs.push_back(prefill_data(ncnn::Mat(c.keys, c.queries), 223u, 0.5f));
    return test_layer(layer, pd, weights, inputs, 1, "prefill width=%d heads=%d q=%d k=%d sources=%d mask=%d",
                      c.width, c.heads, c.queries, c.keys, c.sources, c.mask);
}

static int prefill_cases()
{
    // The single-input form shares one GPU tensor for all three projections.
    // Also exercise three equal views and non-square, independently sized K/V.
    const Prefill cases[] = {
        {64, 12, 145, 145, 1, 0},
        {64, 12, 145, 145, 3, 0},
        {64, 4, 128, 96, 2, 0},
        {64, 4, 128, 97, 2, 0},
        {64, 4, 127, 145, 3, 0},
        {64, 4, 129, 159, 3, 0},
        {64, 4, 131, 160, 3, 0},
        {64, 4, 133, 161, 3, 0},
        {64, 4, 135, 159, 3, 1},
        {64, 2, 63, 63, 1, 0},
        {64, 2, 64, 64, 1, 0},
        {64, 4, 83, 224, 2, 0},
        {64, 4, 85, 225, 3, 0},
        {64, 4, 88, 263, 3, 2},
        {64, 4, 89, 288, 3, 0},
        {64, 4, 91, 289, 3, 0},
        {64, 12, 127, 127, 1, 0},
        {64, 12, 144, 144, 1, 0},
        {64, 12, 192, 192, 1, 0},
        {64, 12, 196, 196, 1, 0},
        {64, 12, 197, 197, 1, 0},
        {64, 12, 257, 257, 1, 0},
        {64, 3, 47, 129, 2, 0},
        {64, 3, 48, 129, 2, 0},
        {64, 6, 97, 47, 3, 0},
        {64, 6, 97, 48, 3, 0},
        {64, 8, 129, 197, 3, 1},
        {64, 4, 145, 73, 3, 0},
        {63, 3, 65, 129, 2, 0},
        {65, 3, 65, 129, 3, 0},
        {80, 4, 145, 193, 3, 0},
        {96, 6, 197, 197, 1, 0},
        {32, 8, 129, 193, 2, 0},
        {64, 8, 32, 32, 1, 0},
        {64, 2, 49, 512, 3, 2},
        {64, 3, 49, 512, 3, 2},
        {64, 3, 49, 1024, 3, 3},
        {64, 1, 49, 1024, 3, 1},
        {64, 2, 49, 1025, 3, 2},
        {64, 1, 49, 4096, 2, 0},
        {64, 1, 49, 4097, 2, 0}
    };
    for (const Prefill& c : cases)
    {
        if (current_precision() != Precision::fp32 && !(c.width == 64 && c.queries == 145 && c.sources == 1)
            && !(c.width == 64 && c.mask))
            continue;
        if (prefill_case(c))
            return 1;
    }
    return 0;
}

int run()
{
    if (current_precision() == Precision::int8)
        return test_quantized_models() || test_check("INT8 cache streams", test_streams);

    if (test_cuda_multiheadattention_attention_mask()
        || test_cuda_multiheadattention(128, 4, 128, 128, 0)
        || test_cuda_multiheadattention(256, 8, 64, 128, 1)
        || test_cuda_multiheadattention(64, 4, 33, 97, 0)
        || test_cuda_multiheadattention(128, 4, 96, 256, 1)
        || test_cache(0, false) || test_cache(5, false) || test_cache(7, true) || prefill_cases())
        return 1;

    if (current_precision() == Precision::fp32)
        return test_check("FP32 cache streams", test_streams) || test_check("FP32 prefill streams", test_prefill_streams);
    return 0;
}

} // namespace test_cuda_multiheadattention
#endif // NCNN_CUDA
