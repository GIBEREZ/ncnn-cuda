// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "case_pipeline.h"

#if NCNN_CUDA
#include "command.h"
#include "gpu.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <limits>

namespace cuda_test {
using namespace ncnn;

size_t populated_inputs(std::string_view layer, const ParamDict& pd, const std::vector<Mat>& inputs)
{
    const size_t count = inputs.size();
    if (!named(layer, {"SDPA", "MultiHeadAttention"}) || !pd.get(7, 0)) return count;
    const size_t mask = pd.get(5, 0) ? 1 : 0;
    if (((layer == "SDPA" && count == 5 + mask) ||
         (layer == "MultiHeadAttention" && count >= 3 + mask && count <= 5 + mask))
        && inputs[count - 2].dims == 0 && inputs[count - 1].dims == 0)
        return count - 2;
    return count;
}

bool use_inplace(const LayerCase& c, const Layer& op)
{
    return c.options.path != Path::forward && op.support_inplace && !c.inputs.empty() && c.inputs.size() == c.reference.size();
}

void apply_shape_hint(const LayerCase& c, Layer& op)
{
    if (c.options.shape_hint)
    {
        op.bottom_shapes = c.inputs;
        op.top_shapes = c.reference;
    }
}

namespace {
// The optimized CPU SDPA may use a private packed cache. The shared
// test inputs and both GPU backends use ordinary per-head K/V rows.
Layer* create_cpu_reference(const char* layer, const ParamDict& pd)
{
    if (named(layer, {"MultiHeadAttention", "SDPA"}) && (pd.get(7, 0) || pd.get(18, 0)))
        return create_layer_naive(layer);
    return create_layer_cpu(layer);
}

Timing cpu_reference(Pipeline& cpu, const std::vector<Mat>& inputs, std::vector<Mat>& reference, int samples,
                     const LayerCase* check = nullptr, bool allow_empty = false)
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
        if (ret != 0 || output.size() != count || std::any_of(output.begin(), output.end(), [allow_empty](const Mat& m) { return m.empty() ? !allow_empty : m.n != 1; }))
            return fail("CPU reference forward");
        if (check && (i == 0 || i == samples))
        {
            for (size_t j = 0; j < count; ++j)
            {
                // x86 attention accepts BF16 inputs but returns its primary result in FP32.
                // Encode only this CPU timing check, after the clock has stopped.
                const bool wide_result = j == 0 && check->precision == Precision::bf16 &&
                    named(check->layer, {"SDPA", "MultiHeadAttention"}) &&
                    output[j].elembits() == 32 && check->reference[j].elembits() == 16;
                const Mat actual = wide_result ? encode(output[j], Precision::bf16) : output[j];
                if (!matches(actual, check->reference[j], *check)) return fail("CPU output differs from reference");
            }
        }
        if (i > 0) elapsed += std::chrono::duration<double, std::milli>(finish - start).count();
        if (i == samples) reference.swap(output);
    }
    return {Status::passed, samples ? elapsed / samples : 0, nullptr};
}

// Selection and byte-copy operations can preserve -128 as well as the
// symmetric quantizer range. Reject a non-integral reference instead of rounding.
static Mat selected_bytes(const Mat& values, bool max_pooling)
{
    if (values.empty() || values.elembits() != 32) return Mat();
    Mat shape = values;
    shape.elemsize = (size_t)values.elempack;
    Mat codes;
    codes.create_like(shape);
    if (codes.empty()) return Mat();
    for (int q = 0; q < values.c; ++q)
    {
        const float* src = values.channel(q);
        signed char* dst = codes.channel(q);
        for (size_t i = 0; i < (size_t)values.w * values.h * values.d * values.elempack; ++i)
        {
            // NCNN uses the minimum storage value for a fully padded max window.
            const float v = max_pooling && src[i] == std::numeric_limits<float>::lowest() ? -128.f : src[i];
            if (!(v >= -128.f && v <= 127.f) || (int)v != v) return Mat();
            dst[i] = (signed char)v;
        }
    }
    return codes;
}

// Match Gemm::load_model exactly. Either matrix may be dynamic for term 2.
// Block codes and Q8_0 multipliers are stored as bytes in the model.
static bool valid_gemm_model(const ParamDict& pd, const std::vector<Mat>& weights)
{
    const int term = pd.get(18, 0);
    const bool a = pd.get(4, 0) == 1;
    const bool b = pd.get(5, 0) == 1;
    const bool bias = pd.get(6, 0) == 1 && pd.get(10, 0) != -1;
    size_t pos = 0;
    auto take = [&](int bits, int width = 0) {
        if (pos >= weights.size()) return false;
        const Mat& m = weights[pos++];
        return m.elembits() == bits && m.elempack == 1 && (!width || (m.dims == 1 && m.w == width));
    };
    if ((a && !take(8)) || (b && !take(8)) || (bias && !take(32))) return false;
    if (term == 2)
    {
        if ((a && !take(32, pd.get(7, 0))) || (b && !take(32, 1))) return false;
    }
    else
    {
        if (a || !b || !take(term == 900 ? 8 : 32)) return false;
        if (term >= 810 && term <= 812 && !take(32, pd.get(9, 0))) return false;
    }
    return pos == weights.size();
}

bool supports_cpu_case(const LayerCase& c, const Layer& op)
{
    const std::string_view layer(c.layer);
    if (c.precision == Precision::fp32 || layer == "Cast") return true;
    // These forwards alias or copy the input bytes for every storage type.
    if (named(layer, {"DeepCopy", "Noop", "Split", "Input", "ExpandDims", "Squeeze", "CopyTo"})) return true;
    if (layer == "Dropout" && c.params.get(0, 1.f) == 1.f) return true;
    if (layer == "MemoryData") return !c.weights.empty() && c.weights[0].elembits() == c.reference[0].elembits();
    if (c.precision == Precision::fp16) return op.support_fp16_storage;
    if (c.precision == Precision::bf16) return op.support_bf16_storage;
    if (native_quantization(layer) || quantized_model(layer, c.params) || op.support_int8_storage) return true;
    if (named(layer, {"Crop", "Flatten", "Packing", "Padding"})) return true;
#if defined(__SSE2__) || defined(__ARM_NEON) || defined(_M_X64)
    if (layer == "ReLU") return c.params.get(0, 0.f) == 0.f;
#endif
    return false;
}

Timing measure_cpu(const LayerCase& c)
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
    return cpu_reference(p, c.inputs, output, repeats, &c, c.reference.front().empty());
}

} // namespace

BackendResults run_layer(const char* layer, const ParamDict& pd, const std::vector<Mat>& model,
                         const std::vector<Mat>& prototypes, int count, const CaseOptions& options)
{
    const Precision precision = options.precision;
    const bool quant = native_quantization(layer);
    const bool cast = std::string_view(layer) == "Cast";
    const bool memory = std::string_view(layer) == "MemoryData";
    const bool narrow = precision == Precision::fp16 || precision == Precision::bf16;
    const std::string_view name(layer);
    const bool w8a8 = gemm_w8a8(name, pd);
    const bool quantized = quantized_model(name, pd);
    const bool floating_io = precision == Precision::int8 && quantized;
    PrecisionInfo info{requested_storage(name, precision, pd)};

    const bool pooling = named(name, {"Pooling", "Pooling1D", "Pooling3D"});
    const bool bytes = precision == Precision::int8;
    if (!supports_cuda_case(layer, precision) ||
        (bytes && pooling && pd.get(0, 0) != 0) ||
        (bytes && name == "Interp" && pd.get(0, 1) != 1) ||
        (bytes && name == "GridSample" && pd.get(0, 1) != 2) ||
        (bytes && name == "Dropout" && pd.get(0, 1.f) != 1.f) ||
        (bytes && name == "ReLU" && pd.get(0, 0.f) != 0.f) ||
        (precision == Precision::int8 && !quantized && named(name, {"Convolution", "ConvolutionDepthWise", "Embed", "Gemm", "InnerProduct", "RNN", "GRU", "LSTM", "SDPA", "MultiHeadAttention"})))
    {
        const Timing pending = unmeasured();
        return {info, pending, skip("unsupported CUDA precision"), pending, pending};
    }
    if (count <= 0)
    {
        const Timing pending = unmeasured();
        return {info, fail("invalid output count"), pending, pending, pending};
    }

    std::vector<Mat> inputs = prototypes, oracle_inputs = prototypes, weights = model;
    const bool convert_inputs = !floating_io && name != "Embed" && precision != Precision::fp32 && (!quant || (name == "Quantize" && narrow));
    const size_t populated = populated_inputs(name, pd, prototypes);
    if (convert_inputs)
    {
        for (size_t i = 0; i < populated; ++i)
        {
            if (bytes && name == "GridSample" && i == 1) continue; // FP32 coordinates
            if (!bytes || prototypes[i].elembits() != 8)
                inputs[i] = encode(prototypes[i], precision);
            if (inputs[i].empty()) break;
            // Cast explicitly interprets its input type. Arithmetic uses the same rounded values in FP32.
            oracle_inputs[i] = cast ? inputs[i] : decode(inputs[i], precision);
            if (name == "ArgMax" && !oracle_inputs[i].empty())
            {
                // The CPU reference scans total(), including padding lost in a precision conversion.
                Mat& decoded = oracle_inputs[i];
                const size_t size = (size_t)decoded.w * decoded.h * decoded.d;
                for (int q = 0; q < decoded.c; ++q)
                {
                    float* ptr = (float*)decoded.data + q * decoded.cstep;
                    std::fill(ptr + size, ptr + decoded.cstep, std::numeric_limits<float>::lowest());
                }
            }
        }
    }
    // Model codes, scales and mixed-precision biases keep their native representation.
    if (narrow && !quant && !memory && !quantized && name != "MultiHeadAttention")
    {
        for (size_t i = 0; i < weights.size(); ++i)
        {
            if (i == 1 && named(name, {"RNN", "GRU", "LSTM", "ConvolutionDepthWise3D", "Deconvolution3D",
                                      "DeconvolutionDepthWise3D", "DeconvolutionDepthWise1D", "DeformableConv2D"}))
                continue; // These CUDA layers retain FP32 bias.
            Mat& weight = weights[i];
            if (weight.elembits() == 32) weight = decode(encode(weight, precision), precision);
        }
    }

    std::vector<Mat> expected(count);
    Pipeline oracle{std::unique_ptr<Layer>(create_cpu_reference(layer, pd)), fp32_options()};
    if (quantized) oracle.opt.use_int8_inference = true;
    const auto empty_mat = [](const Mat& m) { return m.empty(); };
    const bool valid_model = name != "Gemm" || !quantized || valid_gemm_model(pd, weights);
    const bool int8_weights = !quantized || name == "Gemm" || (name == "SDPA" && weights.empty()) ||
                              (!weights.empty() && weights.front().elembits() == 8);
    bool valid_attention = true;
    if (name == "MultiHeadAttention" && quantized)
    {
        const int term = pd.get(18, 0);
        valid_attention = weights.size() == (term >= 400 && term % 100 / 10 == 1 ? 16u : 12u);
        for (size_t i = 0; valid_attention && i < weights.size(); ++i)
            valid_attention = weights[i].elembits() == (i < 8 && i % 2 == 0 ? 8 : 32);
    }
    const bool recurrent = named(name, {"RNN", "GRU", "LSTM"});
    const bool valid_recurrent = !recurrent || !quantized ||
        (weights.size() == (name == "LSTM" && pd.get(3, pd.get(0, 0)) != pd.get(0, 0) ? 6u : 5u) &&
         weights[1].elembits() == 32 && weights[2].elembits() == 8 &&
         std::all_of(weights.begin() + 3, weights.end(), [](const Mat& m) { return m.elembits() == 32; }));
    const bool prepared = valid_model && int8_weights && valid_attention && valid_recurrent && oracle.op && oracle.op->load_param(pd) == 0 &&
        std::none_of(inputs.begin(), inputs.begin() + populated, empty_mat) &&
        std::none_of(oracle_inputs.begin(), oracle_inputs.begin() + populated, empty_mat) &&
        std::none_of(weights.begin(), weights.end(), empty_mat) && oracle.prepare(weights);
    // An out-of-range diagonal has no elements.
    const bool allow_empty = count == 1 && name == "Diag" && prototypes.size() == 1 && prototypes[0].dims == 2 &&
        (pd.get(0, 0) >= prototypes[0].w || pd.get(0, 0) <= -prototypes[0].h);
    Timing reference = prepared ? cpu_reference(oracle, oracle_inputs, expected, 0, nullptr, allow_empty) : fail("CPU reference setup");
    // Keep the CPU oracle in its native representation for W8A8 timing.
    // Encoding creates new Mats, so a shallow snapshot is sufficient.
    const std::vector<Mat> native_output = w8a8 ? expected : std::vector<Mat>();
    const bool convert_output = !floating_io && !cast && name != "ArgMax" && precision != Precision::fp32 && !(memory && precision == Precision::int8) &&
                                !(w8a8 && pd.get(13, 0) == 1) &&
                                (!quant || (name == "Dequantize" && narrow));
    if (reference.status == Status::passed && convert_output && !expected.front().empty())
    {
        const bool select = bytes && (pooling || named(name, {"Interp", "GridSample", "Dropout", "ReLU", "Packing",
            "Input", "CopyTo", "Diag", "Squeeze", "ExpandDims", "Flip", "Concat", "Crop", "DeepCopy", "Flatten",
            "Noop", "Permute", "PixelShuffle", "Reorg", "Reshape", "ShuffleChannel", "Slice", "Split", "Tile", "Unfold"}));
        for (auto& m : expected) m = select ? selected_bytes(m, pooling) : encode(m, precision);
        if (std::any_of(expected.begin(), expected.end(), empty_mat)) reference = fail("reference storage conversion");
    }
    if (reference.status != Status::passed)
    {
        const Timing pending = unmeasured("no valid CPU reference");
        return {info, reference, pending, pending, pending};
    }

    const LayerCase c{layer, precision, pd, weights, inputs, expected, options};
    BackendResults result{info, reference, unmeasured(), unmeasured(), unmeasured()};
    result.cuda = measure_cuda(c, result.info, result.first);
    if (options.benchmark)
    {
        result.cpu = unmeasured();
        // Never publish a timing comparison for an invalid device result.
        if (result.cuda.status != Status::passed) return result;
        if (w8a8)
        {
            const LayerCase host{layer, Precision::fp32, pd, weights, oracle_inputs, native_output, options};
            result.cpu = measure_cpu(host);
        }
        else result.cpu = measure_cpu(c);
    }

    int device;
    cudaDeviceProp prop{};
    const bool have_uuid = cudaGetDevice(&device) == cudaSuccess && cudaGetDeviceProperties(&prop, device) == cudaSuccess;
    if (have_uuid)
    {
        const char hex[] = "0123456789abcdef";
        for (unsigned char byte : prop.uuid.bytes)
        {
            result.device_uuid += hex[byte >> 4];
            result.device_uuid += hex[byte & 15];
        }
    }
#if NCNN_VULKAN
    result.vulkan = measure_vk(c, have_uuid ? prop.uuid.bytes : nullptr, result.same_device);
#else
    result.vulkan = skip("local ncnn built without Vulkan");
#endif
    if (options.benchmark && result.cpu.status != Status::failed &&
        result.vulkan.status == Status::passed && result.same_device)
    {
        PrecisionInfo repeat;
        result.cuda_repeat = measure_cuda(c, repeat, result.final);
        if (result.cuda_repeat.status == Status::passed &&
            (repeat.storage != result.info.storage || std::string_view(repeat.operation) != result.info.operation ||
             std::string_view(repeat.accumulation) != result.info.accumulation || repeat.model != result.info.model ||
             result.first.inplace != result.final.inplace || result.first.input_bits != result.final.input_bits ||
             result.first.output_bits != result.final.output_bits))
            result.cuda_repeat = fail("CUDA precision or dispatch changed between measurements");
    }
    return result;
}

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

} // namespace cuda_test
#endif // NCNN_CUDA
