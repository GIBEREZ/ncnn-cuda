// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "layer_case.h"

#if NCNN_CUDA
#include <algorithm>
#if NCNN_TEST_GEMM
#include "cuda/gemm_cuda.h"
#endif
#if NCNN_TEST_MATMUL
#include "cuda/matmul_cuda.h"
#endif

namespace cuda_test {
using namespace ncnn;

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

bool named(std::string_view layer, std::initializer_list<std::string_view> names)
{
    return std::find(names.begin(), names.end(), layer) != names.end();
}

bool native_quantization(std::string_view layer)
{
    return named(layer, {"Quantize", "Dequantize", "Requantize"});
}

bool gemm_w8a8(std::string_view layer, const ParamDict& pd)
{
    return layer == "Gemm" && pd.get(18, 0) == 2;
}

bool quantized_model(std::string_view layer, const ParamDict& pd)
{
    if (named(layer, {"Embed", "SDPA", "MultiHeadAttention"})) return pd.get(18, 0) != 0;
    if (layer == "Gemm")
    {
        const int term = pd.get(18, 0);
        return term == 2 || (term >= 800 && term <= 802) || (term >= 810 && term <= 812) || (term >= 900 && term <= 902);
    }
    return named(layer, {"Convolution", "ConvolutionDepthWise", "InnerProduct", "RNN", "GRU", "LSTM"}) && pd.get(8, 0) != 0;
}

static const char* cast_type(int type)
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

    if (layer == "Embed") return std::string("INT32>") + (precision == Precision::int8 ? "FP32" : precision_name(precision));
    if (layer == "ArgMax" && precision != Precision::fp32) return std::string(precision_name(precision)) + ">FP32";
    if (precision == Precision::int8 && quantized_model(layer, pd)) return "FP32";
    const char* floating = precision == Precision::int8 ? "FP32" : precision_name(precision);
    if (layer == "Quantize") return std::string(floating) + ">INT8";
    if (layer == "Dequantize") return std::string("INT32>") + floating;
    if (layer == "Requantize") return "INT32>INT8";
    return precision_name(precision);
}

static const char* activation_storage(int bits, const Option& opt)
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
PrecisionInfo cuda_precision(const LayerCase& c, const Option& opt, bool inplace)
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
    if (layer == "Cast" || layer == "Embed" || native_quantization(layer))
        storage = requested_storage(layer, c.precision, pd);
    else if (!output.empty() && output.elembits() != bits)
        storage += std::string(">") + activation_storage(output.elembits(), opt);

    if (layer == "SDPA" && quantized_model(layer, pd) && opt.use_int8_inference)
        return {storage, "INT8/FP32", "INT32/FP32", "dynamic_qk_pv=INT8 scales=FP32"};
    if (layer == "MultiHeadAttention" && quantized_model(layer, pd) && opt.use_int8_inference)
    {
        const int term = pd.get(18, 0);
        // W8 projections quantize activation blocks and rescale INT32 dot products before FP32 attention.
        if ((term >= 800 && term <= 802) || (term >= 810 && term <= 812))
            return {storage, "INT8/FP32", "INT32/FP32", "block_weight_bits=8 projections=W8A8 attention=FP32"};
        if (term >= 400)
            return {storage, "FP32", "FP32", "block_weight_bits=" + std::to_string(term / 100)};
        return {storage, "INT8/FP32", "INT32/FP32", "weights=INT8 scales=FP32"};
    }
    if (bits == 8)
    {
        if (layer == "ReLU" && pd.get(0, 0.f) == 0.f) return {storage, "INT8", "N/A"};
        if (layer == "ArgMax") return {storage, "INT8", "N/A"};
        if (layer == "Dropout" && pd.get(0, 1.f) == 1.f) return {storage, "N/A", "N/A"};
        if (layer == "GridSample" && pd.get(0, 1) == 2) return {storage, "N/A", "N/A", "grid=FP32"};
        if (named(layer, {"Pooling", "Pooling1D", "Pooling3D"}) && pd.get(0, 0) == 0)
            return {storage, "INT8", "N/A"};
    }
    if (layer == "Embed" && pd.get(18, 0) == 900)
        return {storage, "FP32", "N/A", "weights=Q8_0 scale_type=FP16"};
    if (layer == "Embed")
        return {storage, quantized_model(layer, pd) || pd.get(2, 0) ? "FP32" : "N/A", "N/A",
                quantized_model(layer, pd) ? "weights=INT8 scale_type=FP32" : std::string("weights=") + activation_storage(output.elembits(), opt)};
    if (named(layer, {"RNN", "GRU", "LSTM"}))
    {
        if (quantized_model(layer, pd) && opt.use_int8_inference)
            return {storage, "INT8/FP32", "INT32/FP32", "recurrent_weights=INT8 scales=FP32 states=FP32"};
        return {storage, "FP32", "FP32", narrow ? ("weights=" + storage + " bias=FP32") : ""};
    }
    if (gemm_w8a8(layer, pd) && opt.use_int8_inference)
    {
        const bool constants = pd.get(4, 0) || pd.get(5, 0);
        return {storage, "INT8", "INT32", constants ? "weights=INT8 scale_type=FP32 CPU_io=FP32" : "dynamic_A_B=INT8 scale_type=FP32 CPU_io=FP32"};
    }
    if (layer == "Gemm" && quantized_model(layer, pd) && opt.use_int8_inference)
    {
        const int term = pd.get(18, 0);
        if (term == 901) return {storage, "FP32", "FP32", "weights=INT8 scale_type=FP32"};
        if (term == 900) return {storage, "INT8/FP32", "INT32/FP32", "weights=Q8_0 scale_type=FP16"};
        return {storage, "INT8/FP32", "INT32/FP32", "weights=INT8 scale_type=FP32 term=" + std::to_string(term)};
    }
#if NCNN_TEST_GEMM
    if (layer == "Gemm" && pd.get(18, 0) == 0)
    {
        const std::string_view algorithm = gemm_cuda_last_algorithm();
        const char* operation = "-";
        if (named(algorithm, {"lt_bf16", "lt_bf16_bias"}))
            operation = "BF16";
        else if (named(algorithm, {"lt_fp16", "lt_fp16_bias"}))
            operation = "FP16";
        else if (named(algorithm, {"blas", "mma"}) && narrow)
            operation = activation_storage(bits, opt);
        else if (named(algorithm, {"standard", "nt_fp32", "lt_fp32", "lt_fp32_bias", "short_dot", "matvec_bias", "tile", "strided"}))
            operation = "FP32";
        return {storage, operation, "FP32", std::string("algorithm=") + std::string(algorithm)};
    }
#endif
    if (int8_dot)
        return {storage, "INT8", "INT32", "weights=INT8 scale_type=FP32"};

    if (storage.find('-') != std::string::npos)
        return {storage};

    // Cast converts representations. Index arithmetic for copies, nearest
    // sampling and layout changes does not operate on the values themselves.
    if (named(layer, {"Input", "Squeeze", "ExpandDims", "CopyTo", "Flip", "Diag", "Cast", "Concat", "Crop", "DeepCopy", "Flatten", "MemoryData", "Noop", "Packing",
                      "Padding", "Permute", "PixelShuffle", "Reorg", "Reshape", "ShuffleChannel", "Slice", "Split", "Tile", "Unfold"}))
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

#if NCNN_TEST_MATMUL
    if (layer == "MatMul")
    {
        MatMulCudaOperation operation;
        if (matmul_cuda_operation(input.elemsize, opt, operation) != 0)
            return {storage};

        const char* type = operation == MatMulCudaOperation::FP16 ? "FP16" : operation == MatMulCudaOperation::BF16 ? "BF16" : "FP32";
        return {storage, type, "FP32"};
    }
#endif
    if (layer == "ReLU" && narrow && pd.get(0, 0.f) == 0.f)
        return {storage, "UINT16", "N/A"}; // sign comparison on the stored bits

    // Other layers request storage only. Do not infer half arithmetic from
    // 16-bit storage or claim FP32 for an unclassified arithmetic mode.
    if (narrow && opt.use_fp16_arithmetic)
        return {storage};

    if (layer == "GridSample" && pd.get(0, 1) == 2) return {storage, "N/A", "N/A"};
    if (layer == "MultiHeadAttention") return {storage, "FP32", "FP32", "weights=FP32"};
    if (layer == "Pooling3D" && !pd.get(4, 0) && pd.get(7, 0) &&
        output.w == input.w && output.h == input.h && output.d == input.d)
        return {storage, "N/A", "N/A"};
    if (named(layer, {"Pooling", "Pooling1D", "Pooling3D"}))
        return {storage, "FP32", pd.get(0, 0) == 0 ? "N/A" : "FP32"};
    if (layer == "Reduction")
    {
        const int op = pd.get(0, 0);
        return {storage, "FP32", op == 4 || op == 5 ? "N/A" : "FP32"}; // MAX, MIN
    }
    if (layer == "Eltwise")
        return {storage, "FP32", pd.get(0, 0) == 1 ? "FP32" : "N/A"}; // SUM

    if (named(layer, {"Convolution", "Convolution3D", "ConvolutionDepthWise", "ConvolutionDepthWise3D", "Deconvolution3D",
                      "DeconvolutionDepthWise3D", "DeconvolutionDepthWise1D", "DeformableConv2D"}))
    {
        // Static 16-bit convolutions pack the filter but retain FP32 bias.
        const bool fp32_bias = narrow && c.weights.size() > 1 && pd.get(5, 0);
        return {storage, "FP32", "FP32", fp32_bias ? "bias=FP32" : ""};
    }
    if (named(layer, {"LayerNorm", "RMSNorm"}))
        return {storage, "FP32", "FP32", narrow && !c.weights.empty() ? "weights=FP32" : ""};
    if (named(layer, {"MVN", "StatisticsPooling", "Fold", "InverseSpectrogram", "Einsum", "PSROIPooling"}))
        return {storage, "FP32", "FP32"};
    if (named(layer, {"Threshold", "ROIPooling"}))
        return {storage, "FP32", "N/A"};
    if (named(layer, {"Convolution1D", "ConvolutionDepthWise1D", "CumulativeSum", "Deconvolution", "Deconvolution1D",
                      "DeconvolutionDepthWise", "Gemm", "InnerProduct", "GridSample", "InstanceNorm", "LRN", "Normalize", "ROIAlign", "SDPA", "Softmax", "Spectrogram"}))
        return {storage, "FP32", "FP32"};

    if (named(layer, {"AbsVal", "ArgMax", "BatchNorm", "Bias", "BinaryOp", "BNLL", "CELU", "Clip", "Dropout",
                      "ELU", "Erf", "Exp", "GELU", "GLU", "HardSigmoid", "HardSwish", "Log", "Mish", "Power", "PReLU", "PriorBox",
                      "ReLU", "RotaryEmbed", "Scale", "SELU", "Shrink", "Sigmoid", "Softplus", "SwiGLU", "Swish", "TanH", "UnaryOp"}))
        return {storage, "FP32", "N/A"};

    // A new layer needs a reviewed rule before it can claim a precision.
    return {storage};
}

// The CUDA classes for some FP32 kernels inherit CPU feature flags. Only select
// storage paths implemented by the device kernel, including byte-preserving copies.
bool supports_cuda_case(std::string_view layer, Precision precision)
{
    if (precision == Precision::fp32) return true;
    if (named(layer, {"Cast", "Crop", "DeepCopy", "Flatten", "MemoryData", "Noop", "Padding", "Reshape", "Split",
                      "Input", "Squeeze", "ExpandDims", "CopyTo", "Diag", "Flip", "Concat", "Slice", "Permute", "Tile",
                      "ShuffleChannel", "PixelShuffle", "Reorg", "Packing", "Unfold"})) return true;
    if (precision == Precision::int8)
    {
#if NCNN_INT8
        return native_quantization(layer) || named(layer, {"Convolution", "ConvolutionDepthWise", "Embed", "Gemm", "InnerProduct",
                                                          "RNN", "GRU", "LSTM", "MultiHeadAttention", "SDPA", "ReLU", "ArgMax",
                                                          "Pooling", "Pooling1D", "Pooling3D", "Interp", "GridSample", "Dropout"});
#else
        return false;
#endif
    }

    // FP16/BF16 select the input of Quantize or the output of Dequantize.
    // Requantize has no floating-point activation tensor.
    return named(layer, {"ArgMax", "Bias", "BNLL", "Exp", "CumulativeSum", "Embed", "RNN", "GRU", "LSTM",
                         "MVN", "StatisticsPooling", "Fold", "InverseSpectrogram", "Einsum", "Threshold",
                         "ROIPooling", "PSROIPooling",
                         "Pooling1D", "Pooling3D", "ConvolutionDepthWise3D", "Deconvolution3D", "DeconvolutionDepthWise3D",
                         "DeconvolutionDepthWise1D", "DeformableConv2D",
                         "AbsVal", "BatchNorm", "BinaryOp", "CELU", "Clip", "Convolution", "Convolution1D",
                         "Convolution3D", "ConvolutionDepthWise", "ConvolutionDepthWise1D", "Deconvolution", "Deconvolution1D",
                         "DeconvolutionDepthWise", "Dequantize", "Dropout", "Eltwise", "ELU", "Erf", "GELU", "Gemm", "GLU", "GridSample",
                         "GroupNorm", "HardSigmoid", "HardSwish", "InnerProduct", "InstanceNorm", "Interp", "LayerNorm",
                         "Log", "LRN", "MatMul", "Mish", "MultiHeadAttention", "Normalize", "Pooling", "Power", "PReLU", "PriorBox",
                         "Quantize", "Reduction", "ReLU", "RMSNorm", "ROIAlign", "RotaryEmbed", "Scale", "SDPA", "SELU",
                         "Shrink", "Sigmoid", "Softmax", "Softplus", "Spectrogram",
                         "SwiGLU", "Swish", "TanH", "UnaryOp"});
}

Mat encode(const Mat& input, Precision precision)
{
    Mat result;
    Option opt = fp32_options();
    if (precision == Precision::fp16) cast_float32_to_float16(input, result, opt);
    else if (precision == Precision::bf16) cast_float32_to_bfloat16(input, result, opt);
    else if (precision == Precision::int8)
    {
        // Some CPU quantizers do not implement every packed-to-scalar
        // combination. Quantize scalar lanes, then restore the original layout.
        Mat scalar = input;
        if (input.elempack != 1)
        {
            convert_packing(input, scalar, 1, opt);
            if (scalar.empty() || scalar.elempack != 1) return Mat();
        }
        Mat scale(1);
        scale[0] = 1.f;
        quantize_to_int8(scalar, result, scale, opt);
        if (!result.empty() && result.elempack != input.elempack)
        {
            Mat packed;
            convert_packing(result, packed, input.elempack, opt);
            if (packed.elempack != input.elempack) return Mat();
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

} // namespace cuda_test
#endif // NCNN_CUDA
