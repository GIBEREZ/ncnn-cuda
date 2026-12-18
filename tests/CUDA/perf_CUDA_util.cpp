// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "perf_CUDA_util.h"
#include "layer.h"
#include "modelbin.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string_view>
#include <initializer_list>
#include <string>
#include <vector>

#if NCNN_CUDA
#include "cuda/matmul_cuda.h"

#ifdef _WIN32
#include <process.h>
#include <windows.h>
#else
#include <cerrno>
#include <spawn.h>
#include <sys/wait.h>
extern char** environ;
#endif
#endif

#if NCNN_VULKAN
#include "command.h"
#include "gpu.h"
#endif

namespace {
using namespace ncnn;
using namespace layer_perf;

constexpr int repeats = 20;

Option fp32_options()
{
    Option opt;
    opt.num_threads = 1;
    opt.use_packing_layout = false;
    opt.use_fp16_packed = opt.use_fp16_storage = opt.use_fp16_arithmetic = false;
    opt.use_fp16_uniform = opt.use_bf16_packed = opt.use_bf16_storage = false;
    opt.use_int8_inference = opt.use_int8_packed = opt.use_int8_storage = opt.use_int8_arithmetic = false;
    opt.use_cooperative_matrix = false;
    return opt;
}

struct PerfCase
{
    const char* layer;
    Precision precision;
    const ParamDict& params;
    const std::vector<Mat>& weights;
    const std::vector<Mat>& inputs;
    const std::vector<Mat>& reference;
};

bool same_shape(const Mat& m, const Mat& ref)
{
    return !m.empty() && !ref.empty() && m.n == ref.n && m.dims == ref.dims && m.w == ref.w && m.h == ref.h &&
           m.d == ref.d && m.c == ref.c && m.elemsize == ref.elemsize && m.elempack == ref.elempack;
}

bool named(std::string_view layer, std::initializer_list<std::string_view> names)
{
    return std::find(names.begin(), names.end(), layer) != names.end();
}

bool exact_output(std::string_view layer)
{
    return named(layer, {"ArgMax", "Cast", "Concat", "Crop", "DeepCopy", "Flatten", "MemoryData", "Noop", "Packing",
                         "Padding", "Permute", "PixelShuffle", "Quantize", "Reorg", "Requantize", "Reshape", "ShuffleChannel",
                         "Slice", "Split", "Tile"});
}

bool native_quantization(std::string_view layer)
{
    return named(layer, {"Quantize", "Dequantize", "Requantize"});
}

bool gemm_w8a8(std::string_view layer, const ParamDict& pd)
{
    return layer == "Gemm" && pd.get(18, 0) == 2;
}

// The optimized CPU SDPA may use a private packed cache. The shared
// test inputs and both GPU backends use ordinary per-head K/V rows.
Layer* create_cpu_reference(const char* layer, const ParamDict& pd)
{
    if (std::string_view(layer) == "SDPA" && pd.get(7, 0))
        return create_layer_naive(layer);
    return create_layer_cpu(layer);
}

size_t populated_inputs(std::string_view layer, const ParamDict& pd, const std::vector<Mat>& inputs)
{
    const size_t count = inputs.size();
    if (layer == "SDPA" && pd.get(7, 0) && count == (pd.get(5, 0) ? 6u : 5u)
        && inputs[count - 2].dims == 0 && inputs[count - 1].dims == 0)
        return count - 2;
    return count;
}

bool matches(const Mat& m, const Mat& ref, const PerfCase& c)
{
    if (!same_shape(m, ref))
    {
        std::fprintf(stderr, "%s output: actual dims=%d [%d,%d,%d,%d] bytes=%zu pack=%d; expected dims=%d [%d,%d,%d,%d] bytes=%zu pack=%d\n",
                     c.layer, m.dims, m.w, m.h, m.d, m.c, m.elemsize, m.elempack,
                     ref.dims, ref.w, ref.h, ref.d, ref.c, ref.elemsize, ref.elempack);
        return false;
    }

    const size_t spatial = (size_t)m.w * m.h * m.d;
    if (exact_output(c.layer) || m.elembits() == 8)
    {
        const size_t bytes = spatial * m.elemsize;
        for (int q = 0; q < m.c; q++)
        {
            const unsigned char* actual = static_cast<const unsigned char*>(m.data) + q * m.cstep * m.elemsize;
            const unsigned char* expected = static_cast<const unsigned char*>(ref.data) + q * ref.cstep * ref.elemsize;
            if (std::memcmp(actual, expected, bytes) != 0)
            {
                const size_t offset = std::mismatch(actual, actual + bytes, expected).first - actual;
                std::fprintf(stderr, "%s channel=%d byte=%zu actual=%02x expected=%02x\n", c.layer, q, offset,
                             (unsigned)actual[offset], (unsigned)expected[offset]);
                return false;
            }
        }
        return true;
    }

    const bool narrow = m.elembits() == 16;
    if (!narrow && m.elembits() != 32) return false;
    auto value = [&](const unsigned char* data, size_t i) {
        if (!narrow) return reinterpret_cast<const float*>(data)[i];
        const unsigned short bits = reinterpret_cast<const unsigned short*>(data)[i];
        return c.precision == Precision::bf16 ? bfloat16_to_float32(bits) : float16_to_float32(bits);
    };
    const float tolerance = narrow ? (c.precision == Precision::bf16 ? 0.01f : 0.002f) : 0.001f;
    for (int q = 0; q < m.c; ++q)
    {
        const auto* actual = static_cast<const unsigned char*>(m.data) + q * m.cstep * m.elemsize;
        const auto* expected = static_cast<const unsigned char*>(ref.data) + q * ref.cstep * ref.elemsize;
        for (size_t i = 0; i < spatial * m.elempack; ++i)
        {
            const float x = value(actual, i), y = value(expected, i);
            if (x == y) continue;
            if (!std::isfinite(x) || !std::isfinite(y) || std::fabs(x - y) > tolerance * std::max(1.f, std::fabs(y)))
            {
                std::fprintf(stderr, "%s channel=%d index=%zu actual=%.9g expected=%.9g\n", c.layer, q, i, x, y);
                return false;
            }
        }
    }
    return true;
}

struct Pipeline
{
    std::unique_ptr<Layer> op;
    Option opt;
    bool created = false;

    bool prepare(const std::vector<Mat>& weights)
    {
        if (op->load_model(ModelBinFromMatArray(weights.data())) != 0) return false;
        created = op->create_pipeline(opt) == 0;
        return created;
    }

    ~Pipeline() { if (created) op->destroy_pipeline(opt); }
};

Timing fail(const char* reason) { return {Status::failed, 0, reason}; }
Timing skip(const char* reason) { return {Status::skipped, 0, reason}; }
Timing unmeasured(const char* reason = "not measured") { return {Status::unmeasured, 0, reason}; }

Timing cpu_reference(Pipeline& cpu, const std::vector<Mat>& inputs, std::vector<Mat>& reference, int samples,
                     const PerfCase* check = nullptr)
{
    const size_t count = reference.size();
    const bool inplace = cpu.op->support_inplace && !inputs.empty() && inputs.size() == count;
    double elapsed = 0;
    for (int i = 0; i <= samples; ++i)
    {
        std::vector<Mat> output(count);
        if (inplace)
            for (size_t j = 0; j < count; ++j) output[j] = inputs[j].clone();
        const auto start = std::chrono::steady_clock::now();
        int ret;
        if (inplace)
            ret = cpu.op->one_blob_only ? cpu.op->forward_inplace(output[0], cpu.opt) : cpu.op->forward_inplace(output, cpu.opt);
        else
            ret = cpu.op->one_blob_only && !inputs.empty() ? cpu.op->forward(inputs[0], output[0], cpu.opt)
                                                           : cpu.op->forward(inputs, output, cpu.opt);
        const auto finish = std::chrono::steady_clock::now();
        if (ret != 0 || output.size() != count || std::any_of(output.begin(), output.end(), [](const Mat& m) { return m.empty() || m.n != 1; }))
            return fail("CPU reference forward");
        if (check && (i == 0 || i == samples))
        {
            for (size_t j = 0; j < count; ++j)
                if (!matches(output[j], check->reference[j], *check)) return fail("CPU output differs from reference");
        }
        if (i > 0) elapsed += std::chrono::duration<double, std::milli>(finish - start).count();
        if (i == samples) reference.swap(output);
    }
    return {Status::passed, samples ? elapsed / samples : 0, nullptr};
}

#if NCNN_CUDA
struct Events
{
    cudaEvent_t start = nullptr, end = nullptr;
    ~Events()
    {
        if (start) cudaEventDestroy(start);
        if (end) cudaEventDestroy(end);
    }
};

const char* cast_type(int type)
{
    switch (type)
    {
    case 1: return "FP32";
    case 2: return "FP16";
    case 3: return "INT8";
    case 4: return "BF16";
    default: return "-";
    }
}

std::string requested_storage(std::string_view layer, Precision precision, const ParamDict& pd)
{
    if (layer == "Cast")
        return std::string(cast_type(pd.get(0, 0))) + ">" + cast_type(pd.get(1, 0));

    const char* floating = precision == Precision::int8 ? "FP32" : precision_name(precision);
    if (layer == "Quantize") return std::string(floating) + ">INT8";
    if (layer == "Dequantize") return std::string("INT32>") + floating;
    if (layer == "Requantize") return "INT32>INT8";
    return precision_name(precision);
}

const char* activation_storage(int bits, const Option& opt)
{
    if (bits == 32) return "FP32";
    if (bits == 8) return "INT8";
    if (bits == 16 && opt.use_fp16_storage != opt.use_bf16_storage)
        return opt.use_bf16_storage ? "BF16" : "FP16";
    return "-";
}

// Mirror CUDA dispatch after checking the uploaded inputs and validating the
// outputs. This is independent of exact_output(), which only controls comparison.
// Accumulation covers sums, products over a reduction axis, scans and dot
// products, not min/max comparisons or fixed elementwise expressions.
PrecisionInfo cuda_precision(const PerfCase& c, const Option& opt, bool inplace)
{
    const std::string_view layer(c.layer);
    const ParamDict& pd = c.params;
    const Mat& output = c.reference.front();
    const Mat& input = c.inputs.empty() ? output : c.inputs.front();
    const int bits = input.elembits();
    const bool narrow = bits == 16;
    const bool int8_dot = named(layer, {"Convolution", "ConvolutionDepthWise", "InnerProduct"})
                          && pd.get(8, 0) && opt.use_int8_inference;

    std::string storage = activation_storage(bits, opt);
    if (layer == "Cast" || native_quantization(layer))
        storage = requested_storage(layer, c.precision, pd);
    else if (output.elembits() != bits)
        storage += std::string(">") + activation_storage(output.elembits(), opt);

    if (gemm_w8a8(layer, pd) && opt.use_int8_inference)
        return {storage, "INT8", "INT32", "weights=INT8 scale_type=FP32 CPU_io=FP32"};
    if (int8_dot)
        return {storage, "INT8", "INT32", "weights=INT8 scale_type=FP32"};

    if (storage.find('-') != std::string::npos)
        return {storage};

    // Cast converts representations. Index arithmetic for copies, nearest
    // sampling and layout changes does not operate on the values themselves.
    if (named(layer, {"Cast", "Concat", "Crop", "DeepCopy", "Flatten", "MemoryData", "Noop", "Packing",
                      "Padding", "Permute", "PixelShuffle", "Reorg", "Reshape", "ShuffleChannel", "Slice", "Split", "Tile"}))
        return {storage, "N/A", "N/A"};
    if (layer == "Dropout" && inplace && pd.get(0, 1.f) == 1.f)
        return {storage, "N/A", "N/A"};
    if (layer == "Interp")
    {
        if (input.dims == 1 || pd.get(0, 0) == 1 || (input.w == output.w && input.h == output.h))
            return {storage, "N/A", "N/A"};
        return {storage, "FP32", "FP32"};
    }
    if (native_quantization(layer))
        return {storage, "FP32", "N/A", "scale_type=FP32"};

    // Other INT8 arithmetic requires an explicit kernel rule.
    if (bits != 32 && !narrow)
        return {storage};

    if (layer == "GroupNorm")
    {
        // Both FP32 kernels compute mean and variance in double. The 16-bit
        // kernel widens values to float, including the affine transform.
        return {storage, narrow ? "FP32" : "FP32/FP64", narrow ? "FP32" : "FP64",
                narrow && !c.weights.empty() ? "weights=FP32" : ""};
    }

    if (layer == "MatMul")
    {
        MatMulCudaOperation operation;
        if (matmul_cuda_operation(input.elemsize, opt, operation) != 0)
            return {storage};

        const char* type = operation == MatMulCudaOperation::FP16 ? "FP16" : operation == MatMulCudaOperation::BF16 ? "BF16" : "FP32";
        return {storage, type, "FP32"};
    }

    // Other layers request storage only. Do not infer half arithmetic from
    // 16-bit storage or claim FP32 for an unclassified arithmetic mode.
    if (narrow && opt.use_fp16_arithmetic)
        return {storage};

    if (layer == "Pooling")
        return {storage, "FP32", pd.get(0, 0) == 0 ? "N/A" : "FP32"};
    if (layer == "Reduction")
    {
        const int op = pd.get(0, 0);
        return {storage, "FP32", op == 4 || op == 5 ? "N/A" : "FP32"}; // MAX, MIN
    }
    if (layer == "Eltwise")
        return {storage, "FP32", pd.get(0, 0) == 1 ? "FP32" : "N/A"}; // SUM

    if (named(layer, {"Convolution", "Convolution3D", "ConvolutionDepthWise"}))
    {
        // Static 16-bit convolutions pack the filter but retain FP32 bias.
        const bool fp32_bias = narrow && c.weights.size() > 1 && pd.get(5, 0);
        return {storage, "FP32", "FP32", fp32_bias ? "bias=FP32" : ""};
    }
    if (named(layer, {"LayerNorm", "RMSNorm"}))
        return {storage, "FP32", "FP32", narrow && !c.weights.empty() ? "weights=FP32" : ""};
    if (named(layer, {"Convolution1D", "ConvolutionDepthWise1D", "CumulativeSum", "Deconvolution", "Deconvolution1D",
                      "DeconvolutionDepthWise", "Gemm", "InnerProduct", "InstanceNorm", "LRN", "Normalize", "SDPA", "Softmax"}))
        return {storage, "FP32", "FP32"};

    if (named(layer, {"AbsVal", "ArgMax", "BatchNorm", "Bias", "BinaryOp", "BNLL", "CELU", "Clip", "Dropout",
                      "ELU", "Erf", "Exp", "GELU", "HardSigmoid", "HardSwish", "Mish", "PReLU", "PriorBox",
                      "ReLU", "RotaryEmbed", "Scale", "SELU", "Sigmoid", "SwiGLU", "Swish", "TanH", "UnaryOp"}))
        return {storage, "FP32", "N/A"};

    // A new layer needs a reviewed rule before it can claim a precision.
    return {storage};
}

Timing measure_cuda(const PerfCase& c, PrecisionInfo& info)
{
    const std::vector<Mat>& inputs = c.inputs;
    const std::vector<Mat>& reference = c.reference;
    Pipeline p{std::unique_ptr<Layer>(create_layer_cuda(c.layer)), fp32_options()};
    if (!p.op) return skip("no CUDA layer");
    p.opt.use_cuda = true;
    // Direct layer calls bypass the allocator setup in Extractor::extract.
    if (!p.opt.blob_cudaallocator && p.opt.use_local_pool_allocator)
    {
        int device;
        if (cudaGetDevice(&device) != cudaSuccess) return fail("CUDA device query");
        p.opt.blob_cudaallocator = CudaAllocator::get_device_pool(device);
    }
    if (!p.opt.workspace_cudaallocator)
        p.opt.workspace_cudaallocator = p.opt.blob_cudaallocator;
    p.opt.use_fp16_storage = c.precision == Precision::fp16;
    p.opt.use_bf16_storage = c.precision == Precision::bf16;
    if (std::string_view(c.layer) == "MatMul" && (p.opt.use_fp16_storage || p.opt.use_bf16_storage))
    {
        p.opt.use_fp16_arithmetic = p.opt.use_fp16_storage;
        p.opt.use_cooperative_matrix = true;
    }
    const bool w8a8 = gemm_w8a8(c.layer, c.params);
    p.opt.use_int8_storage = c.precision == Precision::int8 || w8a8;
    p.opt.use_int8_inference = p.opt.use_int8_storage;
    if (w8a8)
    {
        p.opt.use_int8_arithmetic = true;
        p.opt.use_cooperative_matrix = true;
    }
    if (p.op->load_param(c.params) != 0) return fail("CUDA load_param");
    if (!p.op->support_cuda) return skip("unsupported CUDA parameters");
    if (w8a8 && (!p.op->support_int8_storage || (p.opt.use_fp16_storage && !p.op->support_fp16_storage) ||
                 (p.opt.use_bf16_storage && !p.op->support_bf16_storage))) return skip("unsupported CUDA W8A8 storage");
    if (!p.prepare(c.weights) || p.op->upload_model(p.opt) != 0) return fail("CUDA model or pipeline");

    std::vector<CudaMat> uploaded;
    const size_t populated = populated_inputs(c.layer, c.params, inputs);
    for (size_t i = 0; i < populated; ++i)
    {
        const Mat& input = inputs[i];
        uploaded.emplace_back(input);
        if (uploaded.back().empty()) return fail("CUDA input upload");
        if (w8a8 && uploaded.size() == 1 && (input.elempack != 1 || uploaded.back().elemsize != (c.precision == Precision::fp32 ? 4u : 2u)))
            return fail("CUDA W8A8 activation storage");
    }
    uploaded.resize(inputs.size());
    const bool inplace = p.op->support_inplace && inputs.size() == reference.size() && !inputs.empty();
    Events events;
    if (cudaEventCreate(&events.start) != cudaSuccess || cudaEventCreate(&events.end) != cudaSuccess)
        return fail("CUDA event creation");
    double total = 0;
    // The first call warms up the kernel and validates it before any sample is accepted.
    for (int i = 0; i <= repeats; ++i)
    {
        std::vector<CudaMat> out(reference.size());
        if (inplace)
        {
            out.resize(inputs.size());
            for (size_t j = 0; j < inputs.size(); ++j)
            {
                out[j].create_like(uploaded[j]);
                if (out[j].empty() || cudaMemcpyAsync(out[j].gpu_data, uploaded[j].gpu_data,
                    uploaded[j].cstep * uploaded[j].c * uploaded[j].elemsize, cudaMemcpyDeviceToDevice, cudaStreamLegacy) != cudaSuccess)
                    return fail("CUDA inplace input reset");
            }
        }
        if (cudaEventRecord(events.start, cudaStreamLegacy) != cudaSuccess) return fail("CUDA start event");
        int ret;
        if (inplace)
            ret = p.op->one_blob_only ? p.op->forward_inplace(out[0], p.opt) : p.op->forward_inplace(out, p.opt);
        else
            ret = p.op->one_blob_only ? p.op->forward(uploaded[0], out[0], p.opt) : p.op->forward(uploaded, out, p.opt);
        if (ret != 0 || cudaGetLastError() != cudaSuccess || cudaEventRecord(events.end, cudaStreamLegacy) != cudaSuccess ||
            cudaEventSynchronize(events.end) != cudaSuccess) return fail("CUDA forward or synchronization");
        float ms = 0;
        if (cudaEventElapsedTime(&ms, events.start, events.end) != cudaSuccess) return fail("CUDA elapsed time");
        if (i > 0) total += ms;
        if (i != 0 && i != repeats) continue;
        if (out.size() != reference.size()) return fail("CUDA output count");
        for (size_t j = 0; j < out.size(); ++j)
        {
            const auto& gpu = out[j];
            const auto& ref = reference[j];
            if (gpu.empty() || gpu.dims != ref.dims || gpu.w != ref.w || gpu.h != ref.h || gpu.d != ref.d ||
                gpu.c != ref.c || gpu.elemsize != ref.elemsize)
            {
                std::fprintf(stderr, "%s CUDA output[%zu]: actual dims=%d [%d,%d,%d,%d] bytes=%zu; expected dims=%d [%d,%d,%d,%d] bytes=%zu\n",
                             c.layer, j, gpu.dims, gpu.w, gpu.h, gpu.d, gpu.c, gpu.elemsize,
                             ref.dims, ref.w, ref.h, ref.d, ref.c, ref.elemsize);
                return fail("CUDA output shape or type");
            }
            if (std::string_view(c.layer) == "DeepCopy" && gpu.gpu_data == uploaded[0].gpu_data)
                return fail("CUDA DeepCopy aliased its input");
            Mat host;
            host.create_like(ref);
            const size_t width = (size_t)gpu.w * gpu.h * gpu.d * gpu.elemsize;
            if (host.empty() || cudaMemcpy2D(host.data, host.cstep * host.elemsize, gpu.gpu_data,
                                            gpu.cstep * gpu.elemsize, width,
                                            gpu.c, cudaMemcpyDeviceToHost) != cudaSuccess) return fail("CUDA readback");
            if (!matches(host, ref, c)) return fail("CUDA output differs from CPU");
        }
    }
    if (!reference.empty())
        info = cuda_precision(c, p.opt, inplace);
    return {Status::passed, total / repeats, nullptr};
}

// The CUDA classes for some FP32 kernels inherit CPU feature flags. Only select
// storage paths implemented by the device kernel, including byte-preserving copies.
bool supports_cuda_case(std::string_view layer, Precision precision)
{
    if (precision == Precision::fp32) return true;
    if (named(layer, {"Cast", "Crop", "DeepCopy", "Flatten", "MemoryData", "Noop", "Padding", "Reshape", "Split"})) return true;
    if (precision == Precision::int8) return native_quantization(layer);

    // FP16/BF16 select the input of Quantize or the output of Dequantize.
    // Requantize has no floating-point activation tensor.
    return named(layer, {"AbsVal", "BatchNorm", "BinaryOp", "CELU", "Clip", "Concat", "Convolution", "Convolution1D",
                         "Convolution3D", "ConvolutionDepthWise", "ConvolutionDepthWise1D", "Deconvolution", "Deconvolution1D",
                         "DeconvolutionDepthWise", "Dequantize", "Dropout", "Eltwise", "ELU", "Erf", "GELU", "Gemm",
                         "GroupNorm", "HardSigmoid", "HardSwish", "InnerProduct", "InstanceNorm", "Interp", "LayerNorm",
                         "LRN", "MatMul", "Mish", "Normalize", "Packing", "Permute", "PixelShuffle", "Pooling", "PReLU", "PriorBox",
                         "Quantize", "Reduction", "ReLU", "Reorg", "RMSNorm", "RotaryEmbed", "Scale", "SDPA", "SELU",
                         "ShuffleChannel", "Sigmoid", "Slice", "Softmax", "SwiGLU", "Swish", "TanH", "Tile", "UnaryOp"});
}

Mat encode(const Mat& input, Precision precision)
{
    Mat result;
    Option opt = fp32_options();
    if (precision == Precision::fp16) cast_float32_to_float16(input, result, opt);
    else if (precision == Precision::bf16) cast_float32_to_bfloat16(input, result, opt);
    else if (precision == Precision::int8)
    {
        Mat scale(1);
        scale[0] = 1.f;
        quantize_to_int8(input, result, scale, opt);
        if (!result.empty() && result.elempack != input.elempack)
        {
            Mat packed;
            convert_packing(result, packed, input.elempack, opt);
            return packed;
        }
    }
    else return input;
    return result;
}

Mat decode(const Mat& input, Precision precision)
{
    Mat result;
    Option opt = fp32_options();
    if (precision == Precision::fp16) cast_float16_to_float32(input, result, opt);
    else if (precision == Precision::bf16) cast_bfloat16_to_float32(input, result, opt);
    else if (precision == Precision::int8) cast_int8_to_float32(input, result, opt);
    else return input;
    return result;
}

bool supports_cpu_case(const PerfCase& c, const Layer& op)
{
    const std::string_view layer(c.layer);
    if (c.precision == Precision::fp32 || layer == "Cast") return true;
    // These forwards alias or copy the input bytes for every storage type.
    if (named(layer, {"DeepCopy", "Noop", "Split"})) return true;
    if (layer == "MemoryData") return !c.weights.empty() && c.weights[0].elembits() == c.reference[0].elembits();
    if (c.precision == Precision::fp16) return op.support_fp16_storage;
    if (c.precision == Precision::bf16) return op.support_bf16_storage;
    if (native_quantization(layer) || op.support_int8_storage) return true;
    if (named(layer, {"Crop", "Flatten", "Packing", "Padding"})) return true;
#if defined(__SSE2__) || defined(__ARM_NEON) || defined(_M_X64)
    if (layer == "ReLU") return c.params.get(0, 0.f) == 0.f;
#endif
    return false;
}

Timing measure_cpu(const PerfCase& c)
{
    Pipeline p{std::unique_ptr<Layer>(create_cpu_reference(c.layer, c.params)), fp32_options()};
    if (!p.op) return skip("no CPU layer");
    if (p.op->load_param(c.params) != 0) return fail("CPU load_param");
    if (!supports_cpu_case(c, *p.op)) return skip("unsupported CPU storage for these parameters");
    p.opt.use_fp16_storage = c.precision == Precision::fp16;
    p.opt.use_bf16_storage = c.precision == Precision::bf16;
    p.opt.use_int8_storage = c.precision == Precision::int8 || native_quantization(c.layer);
    p.opt.use_int8_inference = p.opt.use_int8_storage || gemm_w8a8(c.layer, c.params);
    if (!p.prepare(c.weights)) return fail("CPU model or pipeline");
    if (!supports_cpu_case(c, *p.op)) return skip("unsupported CPU pipeline storage");
    std::vector<Mat> output(c.reference.size());
    return cpu_reference(p, c.inputs, output, repeats, &c);
}

#if NCNN_VULKAN
Timing measure_vk(const PerfCase& c, const char* cuda_uuid, bool& same_device);
#endif

void measure_case(const char* layer, const ParamDict& pd, const std::vector<Mat>& model, const std::vector<Mat>& prototypes,
                  int count, const char* format, va_list args)
{
    std::string description;
    for (const auto& m : prototypes)
    {
        if (!description.empty()) description += ",";
        description += "[" + std::to_string(m.w);
        if (m.dims >= 2) description += "x" + std::to_string(m.h);
        if (m.dims == 4) description += "x" + std::to_string(m.d);
        if (m.dims >= 3) description += "x" + std::to_string(m.c);
        description += "]";
    }
    if (format)
    {
        char buf[512];
        std::vsnprintf(buf, sizeof(buf), format, args);
        description += " ";
        description += buf;
    }

    // Keep the active shape in the worker log even if the backend terminates the process.
    std::fprintf(stderr, "%s %s %s\n", layer, precision_name(current_precision()), description.c_str());
    std::fflush(stderr);
    const Precision precision = current_precision();
    const int input_pack = prototypes.empty() ? 1 : prototypes.front().elempack;
    const bool quant = native_quantization(layer);
    const bool cast = std::string_view(layer) == "Cast";
    const bool memory = std::string_view(layer) == "MemoryData";
    const bool narrow = precision == Precision::fp16 || precision == Precision::bf16;
    const std::string_view name(layer);
    const bool w8a8 = gemm_w8a8(name, pd);
    PrecisionInfo info{requested_storage(name, precision, pd)};

    std::vector<Mat> inputs = prototypes, oracle_inputs = prototypes, weights = model;
    const bool convert_inputs = precision != Precision::fp32 && (!quant || (name == "Quantize" && narrow));
    const size_t populated = populated_inputs(name, pd, prototypes);
    if (convert_inputs)
    {
        for (size_t i = 0; i < populated; ++i)
        {
            inputs[i] = encode(prototypes[i], precision);
            if (inputs[i].empty()) break;
            // Cast explicitly interprets its input type. Arithmetic uses the same rounded values in FP32.
            oracle_inputs[i] = cast ? inputs[i] : decode(inputs[i], precision);
        }
    }
    // W8A8 takes an INT8 matrix followed by an optional FP32 bias and an FP32 scale.
    if (narrow && !quant && !memory && !w8a8)
        for (auto& weight : weights)
            if (weight.elembits() == 32) weight = decode(encode(weight, precision), precision);

    std::vector<Mat> expected(count);
    Pipeline oracle{std::unique_ptr<Layer>(create_cpu_reference(layer, pd)), fp32_options()};
    if (w8a8) oracle.opt.use_int8_inference = true;
    const auto empty_mat = [](const Mat& m) { return m.empty(); };
    const bool has_gemm_bias = w8a8 && pd.get(6, 0) == 1 && pd.get(10, 0) != -1;
    const bool valid_model = !w8a8 || (pd.get(4, 0) == 0 && pd.get(5, 0) == 1 &&
        weights.size() == (has_gemm_bias ? 3u : 2u) && weights.front().elembits() == 8 &&
        weights.back().elembits() == 32 && weights.back().w == 1 && (!has_gemm_bias || weights[1].elembits() == 32));
    const bool prepared = valid_model && count > 0 && oracle.op && oracle.op->load_param(pd) == 0 &&
        std::none_of(inputs.begin(), inputs.begin() + populated, empty_mat) &&
        std::none_of(oracle_inputs.begin(), oracle_inputs.begin() + populated, empty_mat) &&
        std::none_of(weights.begin(), weights.end(), empty_mat) && oracle.prepare(weights);
    Timing reference = prepared ? cpu_reference(oracle, oracle_inputs, expected, 0) : fail("CPU reference setup");
    // The CPU INT8 Gemm consumes FP32 activations. Time the same rounded values used by the oracle.
    Timing cpu_time = unmeasured();
    if (w8a8 && reference.status == Status::passed)
    {
        std::fprintf(stderr, "CPU measurement (W8A8 with decoded FP32 activations)\n");
        const PerfCase check{layer, Precision::fp32, pd, weights, oracle_inputs, expected};
        cpu_time = measure_cpu(check);
    }
    const bool convert_output = !cast && precision != Precision::fp32 && !(memory && precision == Precision::int8) &&
                                !(w8a8 && pd.get(13, 0) == 1) &&
                                (!quant || (name == "Dequantize" && narrow));
    if (reference.status == Status::passed && convert_output)
    {
        for (auto& m : expected) m = encode(m, precision);
        if (std::any_of(expected.begin(), expected.end(), empty_mat)) reference = fail("reference storage conversion");
    }
    if (reference.status != Status::passed)
    {
        const Timing pending = unmeasured("no valid CPU reference");
        record_case(layer, description.c_str(), input_pack, info, reference, pending, pending, pending);
        return;
    }

    const PerfCase c{layer, precision, pd, weights, inputs, expected};
    if (!w8a8)
    {
        std::fprintf(stderr, "CPU measurement\n");
        cpu_time = measure_cpu(c);
    }
    bool same_device = false;
#if NCNN_VULKAN
    int device;
    cudaDeviceProp prop{};
    const bool have_cuda_uuid = cudaGetDevice(&device) == cudaSuccess && cudaGetDeviceProperties(&prop, device) == cudaSuccess;
    std::fprintf(stderr, "Vulkan validation and measurement\n");
    const Timing vulkan = measure_vk(c, have_cuda_uuid ? prop.uuid.bytes : nullptr, same_device);
#else
    const Timing vulkan = skip("local ncnn built without Vulkan");
#endif
    Timing cuda = skip("unsupported CUDA precision");
    Timing cuda_repeat = unmeasured();
    if (supports_cuda_case(layer, precision))
    {
        std::fprintf(stderr, "CUDA validation and first measurement\n");
        cuda = measure_cuda(c, info);
        if (cuda.status == Status::passed && vulkan.status == Status::passed && same_device)
        {
            std::fprintf(stderr, "CUDA repeat measurement\n");
            cuda_repeat = measure_cuda(c, info);
        }
    }
    record_case(layer, description.c_str(), input_pack, info, cpu_time, cuda, vulkan, cuda_repeat);
}
#endif // NCNN_CUDA

#if NCNN_VULKAN
const VulkanDevice* find_device(const char* cuda_uuid, bool& same_device)
{
    if (create_gpu_instance() != 0 || get_gpu_count() == 0) return nullptr;
    if (cuda_uuid && vkGetPhysicalDeviceProperties2KHR)
    {
        for (int i = 0; i < get_gpu_count(); ++i)
        {
            VkPhysicalDeviceIDProperties ids{};
            ids.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
            VkPhysicalDeviceProperties2KHR properties{};
            properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2_KHR;
            properties.pNext = &ids;
            vkGetPhysicalDeviceProperties2KHR(get_gpu_info(i).physicalDevice(), &properties);
            if (std::memcmp(ids.deviceUUID, cuda_uuid, sizeof(ids.deviceUUID)) == 0)
            {
                same_device = true;
                return get_gpu_device(i);
            }
        }
    }
    return get_gpu_device();
}

Timing measure_vk(const PerfCase& c, const char* cuda_uuid, bool& same_device)
{
    const VulkanDevice* device = find_device(cuda_uuid, same_device);
    if (!device || !device->is_valid()) return skip("no usable Vulkan device");
    VkBlobAllocator blobs(device);
    VkStagingAllocator staging(device);
    VkWeightAllocator weight_gpu(device);
    VkWeightStagingAllocator weight_staging(device);
    Pipeline p{std::unique_ptr<Layer>(create_layer_vulkan(c.layer)), fp32_options()};
    if (!p.op) return skip("no Vulkan layer");
    p.op->vkdev = device;
    p.opt.use_vulkan_compute = true;
    p.opt.blob_vkallocator = p.opt.workspace_vkallocator = &blobs;
    p.opt.staging_vkallocator = &staging;
    const ParamDict& pd = c.params;
    const bool cast = std::string_view(c.layer) == "Cast";
    if (cast && !(pd.get(0, 0) == 1 && pd.get(1, 0) == 2) && !(pd.get(0, 0) == 2 && pd.get(1, 0) == 1))
        return skip("no Vulkan Cast shader for these types");
    if (std::string_view(c.layer) == "Packing" && pd.get(0, 1) != 1 && pd.get(0, 1) != 4)
        return skip("no Vulkan shader for requested packing");
    p.opt.use_fp16_storage = c.precision == Precision::fp16 || cast;
    p.opt.use_bf16_storage = c.precision == Precision::bf16;
    if (std::string_view(c.layer) == "MatMul" && (p.opt.use_fp16_storage || p.opt.use_bf16_storage))
    {
        p.opt.use_fp16_arithmetic = p.opt.use_fp16_storage && device->info.support_fp16_arithmetic();
        p.opt.use_cooperative_matrix = device->info.support_cooperative_matrix();
    }
    const bool w8a8 = gemm_w8a8(c.layer, pd);
    p.opt.use_int8_storage = c.precision == Precision::int8 || native_quantization(c.layer) || w8a8;
    if (w8a8)
    {
        p.opt.use_int8_inference = true;
        p.opt.use_int8_arithmetic = device->info.support_int8_arithmetic();
        p.opt.use_cooperative_matrix = device->info.support_int8_cooperative_matrix();
    }
    if ((p.opt.use_fp16_storage && !device->info.support_fp16_storage()) ||
        (p.opt.use_bf16_storage && !device->info.support_bf16_storage()) ||
        (p.opt.use_int8_storage && !device->info.support_int8_storage())) return skip("unsupported Vulkan device storage");
    if (p.op->load_param(pd) != 0) return fail("Vulkan load_param");
    if (!p.op->support_vulkan) return skip("unsupported Vulkan parameters");
    if (c.precision == Precision::int8 && !native_quantization(c.layer) && !p.op->support_int8_storage &&
        !named(c.layer, {"Flatten", "Padding", "MemoryData", "Noop", "Split", "DeepCopy"})) return skip("no Vulkan INT8 shader for these parameters");
    for (const Mat& weight : c.weights)
        if (weight.empty()) return fail("Vulkan host weights");
    if (!p.prepare(c.weights)) return fail("Vulkan model or pipeline");
    if (!p.op->support_vulkan) return skip("unsupported Vulkan pipeline");
    {
        Option upload = p.opt;
        upload.blob_vkallocator = upload.workspace_vkallocator = &weight_gpu;
        upload.staging_vkallocator = &weight_staging;
        VkTransfer cmd(device);
        if (p.op->upload_model(cmd, upload) != 0 || cmd.submit_and_wait() != 0) return fail("Vulkan model upload");
    }
    std::vector<VkMat> inputs(c.inputs.size());
    {
        VkCompute cmd(device);
        const size_t populated = populated_inputs(c.layer, c.params, c.inputs);
        for (size_t i = 0; i < populated; ++i)
        {
            const Mat& input = c.inputs[i];
            if (input.empty()) return fail("Vulkan host input");
            if (p.op->support_vulkan_packing && c.precision != Precision::int8 && !native_quantization(c.layer) &&
                !cast && std::string_view(c.layer) != "Packing")
                cmd.record_upload(input, inputs[i], p.opt);
            else
                cmd.record_clone(input, inputs[i], p.opt);
            if (inputs[i].empty()) return fail("Vulkan input upload");
        }
        if (cmd.submit_and_wait() != 0) return fail("Vulkan input submission");
    }
    const bool inplace = p.op->support_inplace && !inputs.empty() && inputs.size() == c.reference.size();
    double total = 0;
    for (int i = 0; i <= repeats; ++i)
    {
        std::vector<VkMat> out(c.reference.size());
        if (inplace)
        {
            out.resize(inputs.size());
            VkCompute reset(device);
            for (size_t j = 0; j < inputs.size(); ++j)
                reset.record_clone(inputs[j], out[j], p.opt);
            if (reset.submit_and_wait() != 0) return fail("Vulkan inplace input reset");
        }
        VkCompute cmd(device);
        int ret;
        if (inplace)
            ret = p.op->one_blob_only ? p.op->forward_inplace(out[0], cmd, p.opt) : p.op->forward_inplace(out, cmd, p.opt);
        else
            ret = p.op->one_blob_only ? p.op->forward(inputs[0], out[0], cmd, p.opt) : p.op->forward(inputs, out, cmd, p.opt);
        if (ret != 0) return fail("Vulkan forward");
        const auto start = std::chrono::steady_clock::now();
        if (cmd.submit_and_wait() != 0) return fail("Vulkan submission");
        const auto end = std::chrono::steady_clock::now();
        if (i > 0) total += std::chrono::duration<double, std::milli>(end - start).count();
        if (i != 0 && i != repeats) continue;
        if (out.size() != c.reference.size()) return fail("Vulkan output count");
        for (size_t j = 0; j < out.size(); ++j)
        {
            if (out[j].empty()) return fail("empty Vulkan output");
            Mat host;
            VkCompute download(device);
            download.record_clone(out[j], host, p.opt);
            if (download.submit_and_wait() != 0) return fail("Vulkan readback");
            if (host.elempack != c.reference[j].elempack)
            {
                Mat unpacked;
                convert_packing(host, unpacked, c.reference[j].elempack, fp32_options());
                host = unpacked;
            }
            if (!matches(host, c.reference[j], c))
                return fail("Vulkan output differs from CPU");
        }
    }
    return {Status::passed, total / repeats, nullptr};
}
#endif // NCNN_VULKAN
} // namespace

#if NCNN_CUDA
namespace layer_perf {
ncnn::Mat make_input(ncnn::Mat shape, float amplitude, float offset, unsigned phase)
{
    // Values cross zero and vary across channels, including on padded feature maps.
    for (int q = 0; q < shape.c; ++q)
    {
        float* values = shape.channel(q);
        for (int i = 0; i < shape.w * shape.h * shape.d; ++i)
        {
            const int index = int((unsigned(i) * 37u + unsigned(q) * 23u + phase) % 129u) - 64;
            values[i] = offset + amplitude * (index / 64.f);
        }
    }
    return shape;
}

long long run_suite_process(const char* executable, const char* suite, const std::string& dir, int row, bool details, unsigned precision_mask)
{
    const std::string mask = std::to_string(precision_mask);
    const std::string start = std::to_string(row);
#ifdef _WIN32
    std::wstring path(32768, L'\0');
    DWORD length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (!length || length == path.size()) return -1;
    path.resize(length);
    const std::wstring name(suite, suite + std::char_traits<char>::length(suite));
    const std::wstring folder(dir.begin(), dir.end()), first(start.begin(), start.end());
    const std::wstring flags(mask.begin(), mask.end());
    const wchar_t* args[] = {L"perf", L"--worker", name.c_str(), folder.c_str(), first.c_str(), details ? L"1" : L"0", flags.c_str(), nullptr};
    return _wspawnv(_P_WAIT, path.c_str(), args);
#else
    const char* args[] = {executable, "--worker", suite, dir.c_str(), start.c_str(), details ? "1" : "0", mask.c_str(), nullptr};
    pid_t child;
    if (posix_spawnp(&child, executable, nullptr, nullptr, const_cast<char**>(args), environ) != 0) return -1;
    int status;
    while (waitpid(child, &status, 0) < 0) { if (errno != EINTR) return -1; }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
#endif
}
} // namespace layer_perf

void measure_perf_layer(const char* layer, const ncnn::ParamDict& pd, const std::vector<ncnn::Mat>& weights,
                        const ncnn::Mat& input, const char* format, ...)
{
    va_list args;
    va_start(args, format);
    measure_case(layer, pd, weights, {input}, 1, format, args);
    va_end(args);
}

void measure_perf_layer(const char* layer, const ncnn::ParamDict& pd, const std::vector<ncnn::Mat>& weights,
                        const std::vector<ncnn::Mat>& inputs, int count, const char* format, ...)
{
    va_list args;
    va_start(args, format);
    measure_case(layer, pd, weights, inputs, count, format, args);
    va_end(args);
}
#endif // NCNN_CUDA
