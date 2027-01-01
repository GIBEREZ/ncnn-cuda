// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "gemm_cuda.h"

#if NCNN_CUDA

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

namespace ncnn {

    Gemm_cuda::Gemm_cuda()
    {
        weight_storage = Unprepared;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

#if NCNN_WEIGHT_QUANT
    int Gemm_cuda::load_weight_params(const ParamDict& pd)
    {
        const int ret = Gemm::load_param(pd);
        if (ret != 0)
            return ret;

        if (output_elempack > 1 || (transA != 0 && transA != 1)
            || (output_transpose != 0 && output_transpose != 1) || (output_N1M != 0 && output_N1M != 1))
        {
            NCNN_LOGE("  *  CUDA Gemm load_param failed  invalid quantized matrix layout or output packing");
            return -1;
        }

        bool supported = false;
        switch (quantize_term)
        {
        case 400: case 401: case 402:
        case 410: case 411: case 412:
        case 600: case 601: case 602:
        case 610: case 611: case 612:
        case 800: case 801: case 802:
        case 810: case 811: case 812:
            supported = weight_scale_type == 0 && !weight_dynamic_int8;
            break;
        case 900:
            supported = weight_bits == 8 && weight_scale_type == 2;
            break;
        case 901:
        case 902:
            supported = weight_bits == 8 && weight_scale_type == 1 && weight_group_size == 0;
            break;
        default:
            break;
        }
        if (weight_rotation && quantize_term != 901 && quantize_term != 902)
            supported = false;

        if (!supported)
        {
            // GGUF Q4_0/Q4_K/Q6_K, ConvRot codebook and dynamic W4A8 block formats
            // are not implemented by the CUDA kernels; run the base CPU path.
            NCNN_LOGE("  *  CUDA Gemm load_param  quantize_term=%d falls back to CPU", quantize_term);
            support_cuda = false;
            support_fp16_storage = false;
            support_bf16_storage = false;
            support_int8_storage = false;
            support_packing = false;
            quant = {};
            return 0;
        }

        support_cuda = true;

        // CUDA accepts half-width activations for all supported weight formats.
        support_fp16_storage = true;
        support_bf16_storage = true;
        quant = {};
        quant.bits = weight_bits;
        quant.block_size = weight_block_size ? weight_block_size : constantK;
        quant.input_scale = weight_has_input_scale;
        quant.rotation = weight_rotation;

        // All INT8 options default to true. W4A8 requires a separate opt-in
        // at model load and keeps exactly the same bytes as the W4A16 model.
        if (quant.bits == 4)
        {
            const char* mode = getenv("NCNN_CUDA_GEMM_W4A8");
            quant.w4a8 = mode && strcmp(mode, "1") == 0;
        }
        return 0;
    }
#endif // NCNN_WEIGHT_QUANT

    int Gemm_cuda::load_param(const ParamDict& pd)
    {
#if NCNN_WEIGHT_QUANT
        // A new K or format invalidates both the packed stride and scale count.
        if (weight_storage == WeightQuantized)
        {
            weight_storage = Unprepared;
            model_B.release();
            model_C.release();
            model_scales.release();
            model_input_scales.release();
        }
#endif // NCNN_WEIGHT_QUANT
#if NCNN_INT8
        if (weight_storage == WeightINT8)
        {
            weight_storage = Unprepared;
            model_A.release();
            model_B.release();
            model_C.release();
            model_scales.release();
        }
#endif // NCNN_INT8
        one_blob_only = false;
        support_cuda = false;
        support_int8_storage = false;
        const int term = pd.get(18, 0);
#if NCNN_WEIGHT_QUANT
        const int ret = term >= 400 ? load_weight_params(pd) : Gemm::load_param(pd);
#else
        const int ret = Gemm::load_param(pd);
#endif // NCNN_WEIGHT_QUANT
        if (ret != 0)
            return ret;

        if (term < 400)
        {
            support_cuda = true;
            support_fp16_storage = true;
            support_bf16_storage = true;
        }

        // Legacy INT8 uses one scale for B. Block-quantized weights have
        // a different layout and must never be read as this format.
        if ((quantize_term && quantize_term < 400 && quantize_term != 2) || (output_elemtype != 0 && output_elemtype != 1))
        {
            NCNN_LOGE("  *  CUDA Gemm load_param failed  quantize_term=%d output_elemtype=%d require unsupported precision", quantize_term, output_elemtype);
            return -1;
        }

        if (quantize_term == 2 && (output_elempack > 1 || (constantA != 0 && constantA != 1)
                                  || (constantB != 0 && constantB != 1) || (transA != 0 && transA != 1)
                                  || (transB != 0 && transB != 1)))
        {
            NCNN_LOGE("  *  CUDA Gemm load_param failed  invalid INT8 matrix layout or output packing");
            return -1;
        }

        if ((constantA && (constantM <= 0 || constantK <= 0 || constantM > INT_MAX / constantK))
            || (constantB && (constantN <= 0 || constantK <= 0 || (term < 400 && constantN > INT_MAX / constantK)))
            || (constantC && (constant_broadcast_type_C < -1 || constant_broadcast_type_C > 4))
            || (constantC && (constant_broadcast_type_C == 1 || constant_broadcast_type_C == 2) && constantM <= 0)
            || (constantC && constant_broadcast_type_C == 3 && (constantM <= 0 || constantN <= 0 || constantM > INT_MAX / constantN))
            || (constantC && constant_broadcast_type_C == 4 && constantN <= 0))
        {
            NCNN_LOGE("  *  CUDA Gemm load_param failed  invalid constant shapes or C broadcast type");
            return -1;
        }
        if (!support_cuda)
        {
            support_int8_storage = false;
            support_fp16_storage = false;
            support_bf16_storage = false;
            support_packing = false;
            return 0;
        }
        support_int8_storage = quantize_term == 2 || quantize_term >= 800;
        return 0;
    }

    static int gemm_cuda_keep_matrix(Mat& host, const char* operand, bool dense = true)
    {
        if (host.empty() || host.dims > 2 || host.n != 1 || host.elempack != 1 ||
            (dense && (host.dims != 2 || (host.elemsize != 4u && host.elemsize != 2u))))
        {
            NCNN_LOGE("  *  CUDA Gemm load_model failed  invalid pack1 matrix %s", operand);
            return -1;
        }

        // A borrowed ModelBin view can expire before upload_model.
        if (!host.refcount)
        {
            Mat copy = host.dims == 1 ? Mat(host.w, host.elemsize) : Mat(host.w, host.h, host.elemsize);
            if (copy.empty())
            {
                NCNN_LOGE("  *  CUDA Gemm load_model failed  %s host allocation failed", operand);
                return -100;
            }
            memcpy(copy.data, host.data, (size_t)host.w * host.h * host.elemsize);
            host = copy;
        }
        return 0;
    }

    static unsigned short gemm_cuda_fp16_weight(float value)
    {
        // ModelBin expands FP16 weights to FP32. The scalar NCNN encoder
        // flushes subnormals, so restore this range in units of 2^-24.
        const float magnitude = fabsf(value);
        if (magnitude > 0.f && magnitude < 1.f / 16384.f)
            return (value < 0.f ? 0x8000u : 0u) | (unsigned short)(magnitude * 16777216.f + 0.5f);

        return float32_to_float16(value);
    }

    static int gemm_cuda_upload(const Mat& host, CudaMat& device, const char* operand, bool narrow, bool bf16,
                                size_t native_size, CudaTransfer& cmd, const Option& opt)
    {
        if (host.empty() || host.elempack != 1 || (!narrow && host.elemsize != native_size))
        {
            NCNN_LOGE("  *  CUDA Gemm load_model failed  missing or incompatible %s storage", operand);
            return -1;
        }

        Mat source = host;
        if (narrow && host.elemsize == 4u)
        {
            Mat packed(host.w, host.h, (size_t)2u);
            if (packed.empty())
            {
                NCNN_LOGE("  *  CUDA Gemm forward failed  %s weight conversion allocation failed", operand);
                return -100;
            }
            const size_t count = (size_t)host.w * host.h;
            const float* src = host;
            unsigned short* dst = packed;
            for (size_t i = 0; i < count; i++)
                dst[i] = bf16 ? float32_to_bfloat16(src[i]) : gemm_cuda_fp16_weight(src[i]);
            source = packed;
        }

        cmd.record_upload(source, device, opt, false);
        if (device.empty())
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  %s upload failed", operand);
            return -100;
        }
        return 0;
    }

#if NCNN_INT8 || NCNN_WEIGHT_QUANT
    static int gemm_cuda_load_bias(const ModelBin& mb, Mat& bias, int type, int M, int N)
    {
        if (type == -1)
            return 0;
        const int w = type == 1 ? M : type >= 3 ? N : 1;
        const int h = type == 2 || type == 3 ? M : 1;
        bias = type < 2 ? mb.load(w, 0) : mb.load(w, h, 0);
        if (bias.empty() || bias.elemsize != 4u || bias.elempack != 1 || bias.w != w || bias.h != h || bias.dims > 2 || bias.n != 1)
        {
            NCNN_LOGE("  *  CUDA Gemm load_model failed  invalid FP32 bias C");
            return -100;
        }
        return 0;
    }
#endif

#if NCNN_WEIGHT_QUANT
    static bool gemm_cuda_weight_shape(const Mat& m, int w, int h, size_t elemsize)
    {
        return !m.empty() && m.dims == 2 && m.n == 1 && m.elempack == 1 && m.w == w && m.h == h && m.elemsize == elemsize;
    }

    // A 32-code W6 group occupies 24 bytes. Only omit the high half
    // when every one of its 96 bits is zero in every group of every row.
    static bool gemm_w6_zero_tail(const Mat& B)
    {
        const unsigned char* data = B;
        const size_t count = (size_t)B.w * B.h / 24;
        for (size_t i = 0; i < count; i++)
        {
            unsigned int tail[3];
            memcpy(tail, data + i * 24 + 12, sizeof(tail));
            if (tail[0] | tail[1] | tail[2])
                return false;
        }
        return true;
    }

    // Store FP16 steps only if each reciprocal reconstructs its original
    // FP32 divisor exactly. The signed weight codes stay unchanged.
    static int gemm_pack_w4_steps(Mat& divisors, int threads)
    {
        const float* d = divisors;
        Mat steps(divisors.w, divisors.h, (size_t)2u);
        if (steps.empty())
        {
            NCNN_LOGE("  *  CUDA Gemm upload_model failed  W4 step allocation failed");
            return -100;
        }
        unsigned short* out = steps;
        // Use the caller's thread count for the independent ranges at upload.
        const int count = divisors.w * divisors.h;
        const int chunk = 16384;
        int failed = 0;
        #pragma omp parallel for num_threads(threads) if(count >= 4 * chunk) reduction(|:failed)
        for (int range = 0; range < (count - 1) / chunk + 1; ++range)
        {
            const int begin = range * chunk;
            const int end = count - begin < chunk ? count : begin + chunk;
            for (int i = begin; i < end; ++i)
            {
                const float x = 1.f / d[i];
                unsigned int bits;
                memcpy(&bits, &x, sizeof(bits));
                // Round normal values to ten fraction bits and reconstruct the FP32 step.
                bits = (bits + 0x1000u) & 0xffffe000u;
                const unsigned int magnitude = bits & 0x7fffffffu;
                float restored;
                unsigned short step;
                if (magnitude >= 0x38800000u && magnitude < 0x47800000u)
                {
                    step = (unsigned short)(((bits >> 16) & 0x8000u) | ((magnitude - 0x38000000u) >> 13));
                    memcpy(&restored, &bits, sizeof(restored));
                }
                else
                {
                    step = gemm_cuda_fp16_weight(x);
                    restored = float16_to_float32(step);
                }
                if ((step & 0x7fff) == 0 || (step & 0x7fff) >= 0x7c00 || 1.f / restored != d[i])
                {
                    failed = 1;
                    break;
                }
                out[i] = step;
            }
        }
        if (!failed)
            divisors = steps;
        return 0;
    }

    // Each block of 16 compact groups must admit one half step and 16 signed
    // coefficients. Store the two code fields, coefficients and steps separately.
    static bool gemm_w6_share_block(const unsigned char* src, unsigned char* dst, int count, int first)
    {
        float values[16];
        bool zero = false;
        float peak = 0.f;
        for (int i = 0; i < 16; ++i)
        {
            const unsigned char* row = src + (size_t)(first + i) * 16;
            float divisor;
            memcpy(&divisor, row + 12, sizeof(float));
            float value = 1.f / divisor;
            if (divisor == 1.f)
            {
                unsigned int codes[3];
                memcpy(codes, row, sizeof(codes));
                if (!(codes[0] | codes[1] | codes[2]))
                {
                    zero = true;
                    value = 0.f;
                }
            }
            values[i] = value;
            if (fabsf(value) > fabsf(peak))
                peak = value;
        }

        // The largest coefficient normally has value -128. A zero group can
        // hide this peak, so allow a smaller coefficient in mixed zero blocks.
        const int limit = zero && peak != 0.f ? 1 : 128;
        for (int factor = 128; factor >= limit; --factor)
        {
            const float expected = peak == 0.f ? 1.f : -peak / factor;
            const unsigned short bits = gemm_cuda_fp16_weight(expected);
            if (!(bits & 0x7fffu) || (bits & 0x7c00u) == 0x7c00u)
                continue;
            const float step = float16_to_float32(bits);
            signed char codes[16];
            int i = 0;
            for (; i < 16; ++i)
            {
                const unsigned char* row = src + (size_t)(first + i) * 16;
                float divisor;
                memcpy(&divisor, row + 12, sizeof(float));
                const float ratio = values[i] / step;
                const int code = (int)(ratio + (ratio < 0.f ? -0.5f : 0.5f));
                if (code < -128 || code > 127 || (code ? 1.f / (step * code) != divisor : values[i] != 0.f || divisor != 1.f))
                    break;
                codes[i] = (signed char)code;
            }
            if (i != 16)
                continue;

            memcpy(dst + count * 13 + first / 8, &bits, sizeof(bits));
            memcpy(dst + count * 12 + first, codes, sizeof(codes));
            for (i = 0; i < 16; ++i)
            {
                const int index = first + i;
                const unsigned char* row = src + (size_t)index * 16;
                memcpy(dst + index * 8, row, 8);
                memcpy(dst + count * 8 + index * 4, row + 8, 4);
            }
            return true;
        }
        return false;
    }

    static int gemm_pack_w6_steps(Mat& matrix, int groups, int threads)
    {
        if (groups % 16 || matrix.w != groups * 16)
            return 0;
        const int count = groups * matrix.h;
        Mat packed(groups / 16 * 210, matrix.h, (size_t)1u);
        if (packed.empty())
        {
            NCNN_LOGE("  *  CUDA Gemm upload_model failed  shared W6 allocation failed");
            return -100;
        }

        const unsigned char* src = matrix;
        unsigned char* dst = packed;
        if (!gemm_w6_share_block(src, dst, count, 0))
            return 0;
        int failed = 0;
        #pragma omp parallel for num_threads(threads) if(count >= 65536) reduction(|:failed)
        for (int first = 16; first < count; first += 16)
        {
            if (!gemm_w6_share_block(src, dst, count, first))
                failed = 1;
        }
        if (!failed)
            matrix = packed;
        return 0;
    }

    int Gemm_cuda::load_weight_model(const ModelBin& mb)
    {
        // Each row starts on a byte boundary. ModelBin aligns the entire
        // untagged matrix to four bytes, including the last partial block.
        const int row_bytes = (int)(((uint64_t)constantK * quant.bits + 7) / 8);
        const int groups = (constantK - 1) / quant.block_size + 1;
        const bool q8_0 = quantize_term == 900;
        const int scale_width = q8_0 ? groups * 2 : groups;
        if (constantN > INT_MAX / row_bytes || constantN > INT_MAX / scale_width)
        {
            NCNN_LOGE("  *  CUDA Gemm load_model failed  packed matrix exceeds ModelBin dimensions");
            return -100;
        }
        const Mat B = mb.load(row_bytes, constantN, quantize_term >= 900 ? 3 : quant.bits);
        if (!gemm_cuda_weight_shape(B, row_bytes, constantN, 1u))
        {
            NCNN_LOGE("  *  CUDA Gemm load_model failed  invalid packed B for quantize_term=%d", quantize_term);
            return -100;
        }
        Mat bias;
        if (constantC && gemm_cuda_load_bias(mb, bias, constant_broadcast_type_C, constantM, constantN))
            return -100;

        // Q8_0 stores little-endian FP16 multipliers. DiT stores FP32
        // multipliers (including zero), whereas block formats use divisors.
        const Mat scales = mb.load(scale_width, constantN, q8_0 ? 3 : 1);
        if (!gemm_cuda_weight_shape(scales, scale_width, constantN, q8_0 ? 1u : 4u))
        {
            NCNN_LOGE("  *  CUDA Gemm load_model failed  invalid B scales");
            return -100;
        }
        // A signed divisor preserves the sign of Q4_0 and Q6_K blocks,
        // including their asymmetric minimum codes (-8 and -32).
        const bool signed_divisor = quantize_term == 400 || quantize_term == 600;
        for (int i = 0; i < groups * constantN; i++)
        {
            if (q8_0 ? (((const unsigned char*)scales.data)[2 * i + 1] & 0x7c) == 0x7c
                     : !isfinite(scales[i]) || (quantize_term < 900 && (signed_divisor ? scales[i] == 0.f : scales[i] <= 0.f)))
            {
                NCNN_LOGE("  *  CUDA Gemm load_model failed  invalid B scale at %d", i);
                return -100;
            }
        }
        Mat input_scales;
        if (quant.input_scale)
        {
            input_scales = mb.load(constantK, 1);
            if (input_scales.empty() || input_scales.dims != 1 || input_scales.w != constantK
                || input_scales.elemsize != 4u || input_scales.elempack != 1 || input_scales.n != 1)
            {
                NCNN_LOGE("  *  CUDA Gemm load_model failed  invalid input scales");
                return -100;
            }
            for (int k = 0; k < constantK; k++)
            {
                if (!isfinite(input_scales[k]))
                {
                    NCNN_LOGE("  *  CUDA Gemm load_model failed  invalid input scale at %d", k);
                    return -100;
                }
            }
        }

        // Interleave 16 signed codes and the original FP32 divisor in one
        // aligned 16-byte record. Only this representation is uploaded.
        const bool w6_zero_tail = quantize_term == 600 && !transA && constantK % 32 == 0 && gemm_w6_zero_tail(B);
        if (w6_zero_tail)
        {
            B_data.create(groups * 16, constantN, (size_t)1u);
            if (B_data.empty())
            {
                NCNN_LOGE("  *  CUDA Gemm load_model failed  compact W6 allocation failed");
                return -100;
            }
            const unsigned char* src = B;
            const float* divisors = scales;
            unsigned char* dst = B_data;
            for (size_t i = 0; i < (size_t)groups * constantN; i++)
            {
                memcpy(dst + i * 16, src + i * 24, 12);
                memcpy(dst + i * 16 + 12, divisors + i, sizeof(float));
            }
        }
        else
        {
            B_data = B;
            host_scales = scales;
        }
        C_data = bias;
        host_input_scales = input_scales;
        int ret = gemm_cuda_keep_matrix(B_data, "packed B", false);
        if (ret == 0 && !C_data.empty())
            ret = gemm_cuda_keep_matrix(C_data, "C", false);
        if (ret == 0 && !w6_zero_tail)
            ret = gemm_cuda_keep_matrix(host_scales, "B scales", false);
        if (ret == 0 && quant.input_scale)
            ret = gemm_cuda_keep_matrix(host_input_scales, "input scales", false);
        return ret;
    }
#endif // NCNN_WEIGHT_QUANT

#if NCNN_INT8
    static int gemm_load_int8_matrix(const ModelBin& mb, Mat& matrix, int rows, int K, bool transpose, const char* operand)
    {
        const int width = transpose ? rows : K;
        const int height = transpose ? K : rows;
        const Mat data = mb.load(width, height, 0);
        if (data.empty() || data.elemsize != 1u || data.elempack != 1 || data.dims != 2 || data.n != 1
            || data.w != width || data.h != height)
        {
            NCNN_LOGE("  *  CUDA Gemm load_model failed  expected signed INT8 matrix %s", operand);
            return -100;
        }

        // Store constant operands as contiguous K rows, irrespective of the
        // serialized layout. Quantization scales always refer to logical rows.
        if (!transpose)
        {
            matrix = data;
            return gemm_cuda_keep_matrix(matrix, operand, false);
        }
        matrix.create(K, rows, (size_t)1u);
        if (matrix.empty())
        {
            NCNN_LOGE("  *  CUDA Gemm load_model failed  INT8 %s transpose allocation failed", operand);
            return -100;
        }
        for (int i = 0; i < rows; i++)
        {
            signed char* dst = matrix.row<signed char>(i);
            for (int k = 0; k < K; k++)
                dst[k] = data.row<const signed char>(k)[i];
        }
        return 0;
    }

    static int gemm_load_int8_scales(const ModelBin& mb, Mat& scales, int count, const char* operand)
    {
        scales = mb.load(count, 1);
        if (scales.empty() || scales.elemsize != 4u || scales.elempack != 1 || scales.dims != 1 || scales.w != count || scales.n != 1)
        {
            NCNN_LOGE("  *  CUDA Gemm load_model failed  expected %d INT8 scales for %s", count, operand);
            return -100;
        }
        for (int i = 0; i < count; ++i)
        {
            if (!isfinite(scales[i]) || scales[i] <= 0.f)
            {
                NCNN_LOGE("  *  CUDA Gemm load_model failed  invalid INT8 scale for %s at %d", operand, i);
                return -100;
            }
        }
        return 0;
    }

    int Gemm_cuda::load_model_int8(const ModelBin& mb)
    {
        // ModelBin serializes only the constant matrices, in A/B/C order,
        // followed by the M scales of A and the single scale of B.
        int ret = 0;
        if (constantA)
            ret = gemm_load_int8_matrix(mb, A_data, constantM, constantK, transA, "A");
        if (!ret && constantB)
            ret = gemm_load_int8_matrix(mb, B_data, constantN, constantK, !transB, "B");
        if (!ret && constantC && constant_broadcast_type_C != -1)
        {
            ret = gemm_cuda_load_bias(mb, C_data, constant_broadcast_type_C, constantM, constantN);
            if (!ret)
                ret = gemm_cuda_keep_matrix(C_data, "C", false);
        }
        if (!ret && constantA)
        {
            ret = gemm_load_int8_scales(mb, A_data_int8_scales, constantM, "A");
            if (!ret)
                ret = gemm_cuda_keep_matrix(A_data_int8_scales, "A scales", false);
        }
        if (!ret && constantB)
        {
            Mat scale;
            ret = gemm_load_int8_scales(mb, scale, 1, "B");
            if (!ret)
                B_data_int8_scale = scale[0];
        }
        return ret;
    }
#endif // NCNN_INT8

    int Gemm_cuda::load_model(const ModelBin& mb)
    {
        model_A.release();
        model_B.release();
        model_C.release();
        weight_storage = Unprepared;
        A_data.release();
        B_data.release();
        C_data.release();
#if NCNN_INT8 || NCNN_WEIGHT_QUANT
        model_scales.release();
#endif
#if NCNN_INT8
        A_data_int8_scales.release();
        B_data_int8_scale = 1.f;
#endif
#if NCNN_WEIGHT_QUANT
        host_scales.release();
        host_input_scales.release();
        model_input_scales.release();
        if (!support_cuda)
            return Gemm::load_model(mb);
        if (quantize_term >= 400)
            return load_weight_model(mb);
#endif // NCNN_WEIGHT_QUANT
#if NCNN_INT8
        if (quantize_term == 2)
            return load_model_int8(mb);
#endif // NCNN_INT8

        int ret = Gemm::load_model(mb);
        if (ret != 0)
            return ret;

        // load_model has no Option. Delay matrix upload until the layer's
        // masked storage options are available. Bias always stays FP32.
        if (constantA)
            ret = gemm_cuda_keep_matrix(A_data, "A");
        if (ret == 0 && constantB)
            ret = gemm_cuda_keep_matrix(B_data, "B");
        if (ret == 0 && constantC && constant_broadcast_type_C != -1)
            ret = gemm_cuda_keep_matrix(C_data, "C", false);
        return ret;
    }

    Gemm_cuda::Storage Gemm_cuda::pipeline_storage(const Option& opt)
    {
        if (opt.use_bf16_storage)
            return WeightBF16;

        // Option enables FP16 storage by default and Net clears fp16_packed.
        // Only opt into FP16 matrix storage for an explicit pack1 pipeline.
        if (opt.use_fp16_storage && !opt.use_packing_layout && !opt.use_fp16_packed)
            return WeightFP16;
        return WeightFP32;
    }

    int Gemm_cuda::create_pipeline(const Option& opt)
    {
        if (!support_cuda)
            return 0;
#if NCNN_WEIGHT_QUANT
        if (quantize_term >= 400)
        {
            // Only a compact W6 matrix carries its divisors inside B.
            const bool compact_w6 = quantize_term == 600 && !transA && constantK % 32 == 0 && B_data.w == constantK / 2;
            if (B_data.empty() || (!compact_w6 && host_scales.empty()))
            {
                NCNN_LOGE("  *  CUDA Gemm create_pipeline failed  missing packed weights");
                return -1;
            }
            return 0;
        }
#endif // NCNN_WEIGHT_QUANT
#if NCNN_INT8
        if (quantize_term == 2)
        {
            if (!opt.use_int8_inference || (constantA && (A_data.empty() || A_data_int8_scales.empty()))
                || (constantB && B_data.empty()))
            {
                NCNN_LOGE("  *  CUDA Gemm create_pipeline failed  INT8 inference disabled or weights missing");
                return -1;
            }
            return 0;
        }
#endif // NCNN_INT8
        return 0;
    }

    int Gemm_cuda::upload_model(CudaTransfer& cmd, const Option& opt)
    {
        if (!support_cuda)
            return 0;
        if (!constantA && !constantB && (!constantC || constant_broadcast_type_C == -1))
            return 0;

        const Storage storage = quantize_term >= 400 ? WeightQuantized : quantize_term == 2 ? WeightINT8 :
                                (constantA || constantB) ? pipeline_storage(opt) : WeightFP32;
        if (weight_storage == storage)
            return 0;
        if (weight_storage != Unprepared && (A_data.elemsize == 2u || B_data.elemsize == 2u))
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  weight storage changed, reload the model");
            return -1;
        }

        const bool narrow = storage == WeightFP16 || storage == WeightBF16;
        const bool bf16 = storage == WeightBF16;
        const bool quantized = storage == WeightINT8 || storage == WeightQuantized;

        // Preserve matrix dimensions, packed bytes, FP32 bias and the native scale representation.
        Option upload = opt;
        upload.use_fp16_storage = false;
        upload.use_bf16_storage = false;
        CudaMat uploaded_A, uploaded_B, uploaded_C;
        const Mat* weight_B = &B_data;
#if NCNN_INT8 || NCNN_WEIGHT_QUANT
        CudaMat uploaded_scales;
#endif
#if NCNN_WEIGHT_QUANT
        CudaMat uploaded_input_scales;
        const bool compact_w6 = quantize_term == 600 && !transA && constantK % 32 == 0 && B_data.w == constantK / 2;
        Mat packed_B;
        if (compact_w6)
        {
            packed_B = B_data;
            const int status = gemm_pack_w6_steps(packed_B, constantK / 32, opt.num_threads > 0 ? opt.num_threads : 1);
            if (status != 0)
                return status;
            weight_B = &packed_B;
        }
#endif // NCNN_WEIGHT_QUANT
        int ret = 0;
        if (constantA)
            ret = gemm_cuda_upload(A_data, uploaded_A, "A", narrow, bf16, quantized ? 1u : 4u, cmd, upload);
#if NCNN_INT8
        if (ret == 0 && constantA && storage == WeightINT8)
            ret = gemm_cuda_upload(A_data_int8_scales, uploaded_scales, "A scales", false, false, 4u, cmd, upload);
#endif // NCNN_INT8
        if (ret == 0 && constantB)
            ret = gemm_cuda_upload(*weight_B, uploaded_B, "B", narrow, bf16, quantized ? 1u : 4u, cmd, upload);
        if (ret == 0 && constantC && constant_broadcast_type_C != -1)
            ret = gemm_cuda_upload(C_data, uploaded_C, "C", false, false, 4u, cmd, upload);
#if NCNN_WEIGHT_QUANT
        if (ret == 0 && storage == WeightQuantized && !compact_w6)
        {
            Mat divisors = host_scales;
            if (quantize_term == 400 && !transA && constantK % 32 == 0 && !quant.w4a8 && divisors.elemsize == 4u)
            {
                ret = gemm_pack_w4_steps(divisors, opt.num_threads > 0 ? opt.num_threads : 1);
                if (ret != 0)
                    return ret;
            }
            ret = gemm_cuda_upload(divisors, uploaded_scales, "B scales", false, false, divisors.elemsize, cmd, upload);
            if (ret == 0 && quant.input_scale)
                ret = gemm_cuda_upload(host_input_scales, uploaded_input_scales, "input scales", false, false, 4u, cmd, upload);
        }
#endif // NCNN_WEIGHT_QUANT
        if (ret != 0)
            return ret;

        model_A = uploaded_A;
        model_B = uploaded_B;
        model_C = uploaded_C;
#if NCNN_INT8 || NCNN_WEIGHT_QUANT
        model_scales = uploaded_scales;
#endif
#if NCNN_WEIGHT_QUANT
        model_input_scales = uploaded_input_scales;
#endif // NCNN_WEIGHT_QUANT
        weight_storage = storage;
        if (opt.lightmode)
        {
            A_data.release();
            B_data.release();
            C_data.release();
#if NCNN_INT8
            A_data_int8_scales.release();
#endif
#if NCNN_WEIGHT_QUANT
            host_scales.release();
            host_input_scales.release();
#endif // NCNN_WEIGHT_QUANT
        }
        return 0;
    }

    static bool gemm_cuda_valid_matrix(const CudaMat& matrix, size_t elemsize)
    {
        return !matrix.empty() && matrix.gpu_data && matrix.elemsize == elemsize;
    }

    // A packed row view may omit the padding after its last channel.
    static bool gemm_cuda_valid_rows(const CudaMat& m)
    {
        if (m.w <= 0 || m.h <= 0 || m.c <= 0 || m.d != 1 || m.dims < 1 || m.dims > 3)
            return false;
        const size_t capacity = m.alloc_bytes / m.elemsize;
        if (m.dims < 3)
            return m.c == 1 && (size_t)m.w * m.h <= capacity;
        return m.h == 1 && m.cstep >= (size_t)m.w && m.cstep <= (size_t)INT_MAX / m.c
               && (m.c - 1) * m.cstep + m.w <= capacity;
    }

    static int gemm_cuda_dynamic_broadcast(const CudaMat& C, int M, int N)
    {
        if (C.dims == 1)
        {
            // The N vector takes precedence for square outputs.
            if (C.w == N)
                return 4;
            if (C.w == M)
                return 1;
        }
        if (C.dims == 2)
        {
            if (C.w == N && C.h == 1)
                return 4;
            if (C.w == N && C.h == M)
                return 3;
            if (C.w == 1 && C.h == M)
                return 2;
        }
        return 0;
    }

    int Gemm_cuda::multiply(const CudaMat& A, const CudaMat& B, const CudaMat& C, CudaMat& output,
                            int M, int N, int K, int broadcast, CudaCompute& cmd, const Option& opt) const
    {
        // Model quantization takes precedence over the activation storage type.
#if NCNN_WEIGHT_QUANT
        if (quantize_term >= 400)
        {
            const int ret = gemm_cuda_weight_quantized(A, B, C, output, model_scales, model_input_scales, quant,
                                                        M, N, K, transA, output_transpose, broadcast, alpha, beta, quantize_term, cmd, opt);
            if (ret != 0)
            {
                NCNN_LOGE("  *  CUDA Gemm forward failed  gemm_cuda_weight_quantized returned %d", ret);
            }
            return ret;
        }
#endif // NCNN_WEIGHT_QUANT
#if NCNN_INT8
        if (quantize_term == 2)
        {
            const int ret = gemm_cuda_int8(A, B, C, model_scales, output, M, N, K, !constantA && transA, constantB || transB,
                                            output_transpose, broadcast, alpha, beta, constantB ? B_data_int8_scale : 1.f, cmd, opt);
            if (ret != 0)
            {
                NCNN_LOGE("  *  CUDA Gemm forward failed  gemm_cuda_int8 returned %d", ret);
            }
            return ret;
        }
#endif // NCNN_INT8

        const bool bf16 = weight_storage == WeightBF16 || (weight_storage != WeightFP16 && opt.use_bf16_storage);
        const int ret = gemm_cuda(A, B, C, output, M, N, K, transA, transB, output_transpose, broadcast, alpha, beta, bf16, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  gemm_cuda returned %d", ret);
        }
        return ret;
    }

    int Gemm_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        return run(&input_blob, 1, output_blob, cmd, opt);
    }

    int Gemm_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
    {
        if (output_blobs.empty())
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  no output slot");
            return -1;
        }
        return run(input_blobs.data(), input_blobs.size(), output_blobs[0], cmd, opt);
    }

    int Gemm_cuda::run(const CudaMat* inputs, size_t input_count, CudaMat& output, CudaCompute& cmd, const Option& opt) const
    {
        if (!support_cuda)
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  parameters require CPU execution");
            return -1;
        }
        NCNN_LOGE("  *  Running CUDA Gemm forward  alpha=%.6f beta=%.6f transA=%d transB=%d constantA=%d constantB=%d constantC=%d broadcastC=%d output_N1M=%d output_transpose=%d quantize_term=%d output_elemtype=%d",
                  alpha, beta, transA, transB, constantA, constantB, constantC,
                  constant_broadcast_type_C, output_N1M, output_transpose, quantize_term, output_elemtype);

        const size_t required_inputs = (size_t)!constantA + !constantB;
        if (input_count < required_inputs)
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  expected %zu matrix inputs, received %zu", required_inputs, input_count);
            return -1;
        }

        const bool has_dynamic = required_inputs || (!constantC && input_count == 1 && !inputs[0].empty());
        const size_t input_size = has_dynamic ? inputs[0].elemsize : 0u;
        if (has_dynamic && input_size != 4u && (input_size != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage)))
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  invalid dynamic input storage");
            return -1;
        }

        const Storage storage = weight_storage;
        const CudaMat& A = constantA ? model_A : inputs[0];
        const CudaMat& B = constantB ? model_B : inputs[!constantA];
        const bool bf16 = storage == WeightBF16;
        const bool narrow_weights = bf16 || storage == WeightFP16;
        const size_t weight_size = storage == WeightINT8 || storage == WeightQuantized ? 1u : narrow_weights ? 2u : 4u;
        const size_t elemsize = has_dynamic ? input_size : storage == WeightINT8 ? (pipeline_storage(opt) == WeightFP32 ? 4u : 2u) : weight_size;
        if ((narrow_weights && input_size == 2u && opt.use_bf16_storage != bf16)
            || !gemm_cuda_valid_matrix(A, constantA ? weight_size : elemsize)
            || !gemm_cuda_valid_matrix(B, constantB ? weight_size : elemsize))
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  empty matrices or incompatible input storage");
            return -1;
        }

        const int a_rows = A.dims == 3 ? A.c : A.h;
        const int b_rows = B.dims == 3 ? B.c : B.h;
        const bool transpose_a = transA && !(storage == WeightINT8 && constantA);
        const bool transpose_b = transB || (storage == WeightINT8 && constantB);
        const int M = transpose_a ? A.w : a_rows;
        const int K = transpose_a ? a_rows : A.w;
        const int N = transpose_b ? b_rows : B.w;
        const int bK = storage == WeightQuantized ? constantK : (transpose_b ? B.w : b_rows);
#if NCNN_WEIGHT_QUANT
        if (quantize_term >= 400 && (storage != WeightQuantized || input_count > (constantC ? 1u : 2u)
                                    || !gemm_cuda_valid_rows(A) || M > INT_MAX / N || M > INT_MAX / constantK))
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  invalid packed weights, input count or activation layout");
            return -1;
        }
#endif // NCNN_WEIGHT_QUANT
#if NCNN_INT8
        if (quantize_term == 2)
        {
            const bool needs_model = constantA || constantB || (constantC && constant_broadcast_type_C != -1);
            if ((needs_model && storage != WeightINT8) || !opt.use_int8_inference || input_count > required_inputs + !constantC
                || (constantA && (!gemm_cuda_valid_matrix(model_scales, 4u) || model_scales.w != M)))
            {
                NCNN_LOGE("  *  CUDA Gemm forward failed  missing INT8 weights, disabled INT8 inference or invalid input count");
                return -1;
            }
            if (!gemm_cuda_valid_rows(A) || !gemm_cuda_valid_rows(B) || M > INT_MAX / N
                || M > INT_MAX / K || N > INT_MAX / K)
            {
                NCNN_LOGE("  *  CUDA Gemm forward failed  invalid INT8 activation shape or stride");
                return -1;
            }
        }
#endif // NCNN_INT8
        if (K != bK)
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  incompatible K dimensions A=%d B=%d", K, bK);
            return -1;
        }

        const CudaMat empty;
        const bool dynamic_bias = !constantC && input_count == required_inputs + 1;
        const CudaMat& C = constantC ? model_C : (dynamic_bias ? inputs[required_inputs] : empty);
        const int broadcast = constantC ? constant_broadcast_type_C : (C.empty() ? -1 : gemm_cuda_dynamic_broadcast(C, M, N));
        // A dynamic bias may stay FP32 even when the product uses 16-bit inputs.
        const bool valid_bias = gemm_cuda_valid_matrix(C, 4u) || (!constantC && gemm_cuda_valid_matrix(C, elemsize));
        if (broadcast >= 0 && (!valid_bias || (quantize_term && !gemm_cuda_valid_rows(C))
                               || (broadcast == 1 && C.w < M) || (broadcast == 2 && C.h < M)
                               || (broadcast == 3 && (C.w != N || C.h < M)) || (broadcast == 4 && C.w < N)))
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  invalid C for broadcast=%d M=%d N=%d", broadcast, M, N);
            return -1;
        }

        const int width = output_transpose ? M : N;
        const int rows = output_transpose ? N : M;
        const int height = output_N1M ? 1 : rows;
        const int channels = output_N1M ? rows : 1;
        const size_t out_elemsize = output_elemtype == 1 ? 4u : elemsize;
        // A private, compatible output can be written directly. Keep a new
        // allocation separate until the launch succeeds, including for aliases.
        const bool reuse = gemm_cuda_valid_matrix(output, out_elemsize) && output.allocator == opt.blob_cudaallocator
                           && output.w == width && output.h == height && output.d == 1 && output.c == channels
                           && output.dims == (output_N1M ? 3 : 2)
                           && (!quantize_term || gemm_cuda_valid_rows(output))
                           && output.refcount && NCNN_XADD(output.refcount, 0) == 1
                           && output.gpu_data != A.gpu_data && output.gpu_data != B.gpu_data && output.gpu_data != C.gpu_data;
        CudaMat allocated;
        CudaMat& result = reuse ? output : allocated;
        if (!reuse)
        {
            if (output_N1M)
                result.create(width, 1, rows, out_elemsize, opt.blob_cudaallocator);
            else
                result.create(width, rows, out_elemsize, opt.blob_cudaallocator);
        }
        if (result.empty())
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  output allocation failed for M=%d N=%d", M, N);
            return -100;
        }

        const int ret = multiply(A, B, C, result, M, N, K, broadcast, cmd, opt);
        if (ret != 0)
            return ret;

        if (!reuse)
            output = result;
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d",
                  output.w, output.h, output.d, output.c, output.dims);
        NCNN_LOGE("  *  CUDA Gemm forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
