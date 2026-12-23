// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "gemm_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime_api.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

namespace ncnn {

    Gemm_cuda::Gemm_cuda()
    {
        weight_storage = Unprepared;
        zipserv_base = -1;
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
        // Packed tiles have no matrix dimensions of their own.
        if (weight_storage == WeightZipServ)
        {
            weight_storage = Unprepared;
            zipserv_base = -1;
            model_B.release();
            model_C.release();
            B_data.release();
        }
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
        one_blob_only = false;
        support_int8_storage = false;
        const int term = pd.get(18, 0);
        if (pd.get(23, 0) && term != 901 && term != 902)
        {
            NCNN_LOGE("  *  CUDA Gemm load_param failed  rotation requires channel-wise INT8 weights");
            return -1;
        }
#if NCNN_WEIGHT_QUANT
        const int ret = term >= 400 ? load_weight_params(pd) : Gemm::load_param(pd);
#else
        const int ret = Gemm::load_param(pd);
#endif // NCNN_WEIGHT_QUANT
        if (ret != 0)
            return ret;

        // Legacy INT8 uses one scale for B. Block-quantized weights have
        // a different layout and must never be read as this format.
        if ((quantize_term && quantize_term < 400 && quantize_term != 2) || (output_elemtype != 0 && output_elemtype != 1))
        {
            NCNN_LOGE("  *  CUDA Gemm load_param failed  quantize_term=%d output_elemtype=%d require unsupported precision", quantize_term, output_elemtype);
            return -1;
        }

        if (quantize_term == 2 && (constantA || constantB != 1 || output_elempack > 1
                                  || (transA != 0 && transA != 1) || (transB != 0 && transB != 1)))
        {
            NCNN_LOGE("  *  CUDA Gemm load_param failed  INT8 requires dynamic A, constant B and pack1 output");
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
        support_int8_storage = quantize_term == 2 || quantize_term >= 800;
        return 0;
    }

    static int gemm_cuda_keep_matrix(Mat& host, const char* operand)
    {
        if (host.empty() || host.dims != 2 || host.n != 1 || host.elempack != 1 || (host.elemsize != 4u && host.elemsize != 2u))
        {
            NCNN_LOGE("  *  CUDA Gemm load_model failed  invalid pack1 matrix %s", operand);
            return -1;
        }

        // A ModelBin view can expire before create_pipeline or a direct
        // forward. Copy only the valid elements, without trailing padding.
        if (!host.refcount)
        {
            Mat copy(host.w, host.h, host.elemsize);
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

    static int gemm_cuda_upload(const Mat& host, CudaMat& device, const char* operand, bool narrow, bool bf16, size_t native_size = 4u)
    {
        if (host.empty() || host.elempack != 1 || (!narrow && host.elemsize != native_size))
        {
            NCNN_LOGE("  *  CUDA Gemm load_model failed  missing or incompatible %s storage", operand);
            return -1;
        }

        const size_t count = (size_t)host.w * host.h;
        const bool convert = narrow && host.elemsize == 4u;
        if (convert)
            device.create(host.w, host.h, (size_t)2u);
        else
            device.create_like(host);
        if (device.empty())
        {
            NCNN_LOGE("  *  CUDA Gemm load_model failed  %s allocation failed", operand);
            return -100;
        }

        // Bound host staging to 2 MiB. Only the final representation goes
        // to the device, including for models decoded to FP32 by ModelBin.
        const size_t chunk = convert && count > 1048576 ? 1048576 : count;
        Mat staging;
        if (convert)
        {
            staging.create((int)chunk, (size_t)2u);
            if (staging.empty())
            {
                NCNN_LOGE("  *  CUDA Gemm load_model failed  %s staging allocation failed", operand);
                return -100;
            }
        }
        for (size_t offset = 0; offset < count; offset += chunk)
        {
            const size_t length = count - offset < chunk ? count - offset : chunk;
            const void* source = host.data;
            if (convert)
            {
                const float* src = (const float*)host.data + offset;
                unsigned short* dst = staging;
                for (size_t i = 0; i < length; i++)
                    dst[i] = bf16 ? float32_to_bfloat16(src[i]) : gemm_cuda_fp16_weight(src[i]);
                source = dst;
            }

            unsigned char* dest = (unsigned char*)device.gpu_data + offset * device.elemsize;
            const cudaError_t status = cudaMemcpy(dest, source, length * device.elemsize, cudaMemcpyHostToDevice);
            if (status != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA Gemm load_model failed  copy %s  %s", operand, cudaGetErrorString(status));
                return -1;
            }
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
        for (int i = 0; i < groups * constantN; i++)
        {
            if (q8_0 ? (((const unsigned char*)scales.data)[2 * i + 1] & 0x7c) == 0x7c
                     : !isfinite(scales[i]) || (quantize_term < 900 && scales[i] <= 0.f))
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

        CudaMat weights;
        int ret = gemm_cuda_upload(B, weights, "packed B", false, false, 1u);
        if (ret == 0 && !bias.empty())
            ret = gemm_cuda_upload(bias, model_C, "C", false, false);
        if (ret == 0)
            ret = gemm_cuda_upload(scales, model_scales, "B scales", false, false, scales.elemsize);
        if (ret == 0 && quant.input_scale)
            ret = gemm_cuda_upload(input_scales, model_input_scales, "input scales", false, false);
        if (ret != 0)
            return ret;

        model_B = weights;
        weight_storage = WeightQuantized;
        return 0;
    }
#endif // NCNN_WEIGHT_QUANT

#if NCNN_INT8
    int Gemm_cuda::load_model_int8(const ModelBin& mb)
    {
        // The serialized order is B, optional C, then the FP32 scale.
        // Validate the scale before indexing it, including truncated models.
        const Mat B = transB ? mb.load(constantK, constantN, 0) : mb.load(constantN, constantK, 0);
        if (B.empty() || B.elemsize != 1u || B.elempack != 1 || B.dims != 2 || B.n != 1
            || B.w != (transB ? constantK : constantN) || B.h != (transB ? constantN : constantK))
        {
            NCNN_LOGE("  *  CUDA Gemm load_model failed  expected signed INT8 matrix B");
            return -100;
        }

        Mat bias;
        if (constantC && gemm_cuda_load_bias(mb, bias, constant_broadcast_type_C, constantM, constantN))
            return -100;

        const Mat scale = mb.load(1, 1);
        if (scale.empty() || scale.elemsize != 4u || scale.elempack != 1 || scale.dims != 1 || scale.w != 1 || scale.n != 1
            || !isfinite(scale[0]) || scale[0] <= 0.f)
        {
            NCNN_LOGE("  *  CUDA Gemm load_model failed  expected one positive finite INT8 weight scale");
            return -100;
        }

        CudaMat weights;
        int ret = gemm_cuda_upload(B, weights, "B", false, false, 1u);
        if (ret == 0 && !bias.empty())
            ret = gemm_cuda_upload(bias, model_C, "C", false, false);
        if (ret != 0)
            return ret;

        model_B = weights;
        B_data_int8_scale = scale[0];
        weight_storage = WeightINT8;
        return 0;
    }
#endif // NCNN_INT8

    int Gemm_cuda::load_model(const ModelBin& mb)
    {
        model_A.release();
        model_B.release();
        model_C.release();
        weight_storage = Unprepared;
        zipserv_base = -1;
        A_data.release();
        B_data.release();
        C_data.release();
#if NCNN_WEIGHT_QUANT
        model_scales.release();
        model_input_scales.release();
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
            ret = gemm_cuda_upload(C_data, model_C, "C", false, false);
        C_data.release();
        return ret;
    }

    // ZipServ encodes the same BF16 bits used by the dense upload.
    static unsigned short gemm_bf16_weight(const Mat& host, int i)
    {
        return host.elemsize == 2u ? ((const unsigned short*)host.data)[i] : float32_to_bfloat16(host[i]);
    }

    // An 8x16 tile follows the B fragment of mma.m16n8k16. When all nonzero
    // magnitudes fit in 11 bits after rebasing, each lane can read four BF16
    // weights with one word and one halfword, without an exception stream.
    static int gemm_pack_compact(const Mat& host, Mat& packed, unsigned origin, int rows, int pitch)
    {
        const int count = pitch * rows;
        packed.create(count + count / 2, (size_t)1u);
        if (packed.empty())
        {
            NCNN_LOGE("  *  CUDA Gemm load_model failed  compact ZipServ staging allocation failed");
            return -100;
        }

        unsigned* words = (unsigned*)packed.data;
        unsigned short* low = (unsigned short*)(words + count / 4);
        for (int n = 0; n < rows; n += 8)
        {
            for (int k = 0; k < pitch; k += 16)
            {
                if (n >= host.h || k >= host.w)
                {
                    memset(words, 0, 128);
                    memset(low, 0, 64);
                    words += 32;
                    low += 32;
                    continue;
                }
                for (int lane = 0; lane < 32; lane++)
                {
                    const int start = (n + lane / 4) * host.w + k + (lane % 4) * 2;
                    unsigned pair[2] = {};
                    for (int j = 0; j < 4; j++)
                    {
                        const int offset = (j / 2) * 8 + j % 2;
                        const unsigned bits = k + offset < host.w ? gemm_bf16_weight(host, start + offset) : 0;
                        const unsigned mag = bits & 0x7fff;
                        // Code zero preserves both signed zeros.
                        const unsigned code = (bits & 0x8000) | (mag ? mag - origin : 0);
                        pair[j / 2] |= code << (16 * (j % 2));
                    }
                    // Fill the four spare bits per halfword with the second
                    // pair's sign and upper three magnitude bits.
                    *words++ = pair[0] | ((pair[1] & 0x07000700u) << 3) | ((pair[1] & 0x80008000u) >> 1);
                    *low++ = (unsigned short)((pair[1] & 255) | ((pair[1] >> 8) & 0xff00));
                }
            }
        }
        return 0;
    }

    static int gemm_pack_zipserv(const Mat& host, Mat& packed, int& base)
    {
        const int count = host.w * host.h;
        int histogram[256] = {};
        unsigned first_mag = 0x8000;
        unsigned last_mag = 0;
        for (int i = 0; i < count; i++)
        {
            const unsigned mag = gemm_bf16_weight(host, i) & 0x7fff;
            histogram[mag >> 7]++;
            if (mag && mag < first_mag)
                first_mag = mag;
            if (mag > last_mag)
                last_mag = mag;
        }
        // Padded columns and reduction tails must still save device memory.
        const int rows = (host.h + 63) / 64 * 64;
        const int pitch = (host.w + 31) / 32 * 32;
        const size_t bytes_compact = (size_t)rows * pitch / 2 * 3;
        if (last_mag && last_mag - first_mag < 2047 && bytes_compact <= INT_MAX && bytes_compact < (size_t)count * 2)
        {
            base = GemmZipCompact | (int)(first_mag - 1);
            return gemm_pack_compact(host, packed, first_mag - 1, rows, pitch);
        }
        if (host.w % 16 != 0)
            return 0;

        // Codes 0..6 cover the most frequent consecutive exponent range.
        // Code 7 escapes to a full exponent, including zeros outside the range.
        int hits = 0;
        int first = 0;
        int sum = 0;
        for (int e = 0; e < 256; e++)
        {
            if (e >= 7)
                sum -= histogram[e - 7];
            sum += histogram[e];
            if (e >= 6 && sum > hits)
            {
                hits = sum;
                first = e - 6;
            }
        }

        const size_t bytes = count + (size_t)(count / 128) * 56 + (count - hits);
        if (bytes >= (size_t)count * 2 || bytes > INT_MAX)
            return 0;

        packed.create((int)bytes, (size_t)1u);
        if (packed.empty())
        {
            NCNN_LOGE("  *  CUDA Gemm load_model failed  ZipServ staging allocation failed");
            return -100;
        }

        unsigned char* mantissa = packed;
        unsigned* maps = (unsigned*)(mantissa + count);
        unsigned* offsets = maps + 12 * (count / 128);
        unsigned char* exceptions = (unsigned char*)(offsets + 2 * (count / 128));
        unsigned cursor = 0;
        for (int n = 0; n < host.h; n += 8)
        {
            for (int k = 0; k < host.w; k += 16)
            {
                const unsigned start = cursor;
                unsigned relative = 0;
                for (int g = 0; g < 4; g++)
                {
                    // One group covers two rows. A bit in each byte belongs
                    // to the same lane, so four codes unpack in parallel.
                    relative |= (cursor - start) << (g * 8);
                    unsigned p0 = 0;
                    unsigned p1 = 0;
                    unsigned p2 = 0;
                    for (int j = 0; j < 4; j++)
                    {
                        for (int lane = 0; lane < 8; lane++)
                        {
                            const int row = n + g * 2 + lane / 4;
                            const int col = k + (lane % 4) * 2 + (j / 2) * 8 + j % 2;
                            const unsigned bits = gemm_bf16_weight(host, row * host.w + col);
                            mantissa[lane * 4 + j] = (unsigned char)((bits & 127) | ((bits >> 8) & 128));
                            const unsigned exponent = (bits >> 7) & 255;
                            unsigned code = exponent - first;
                            if (code >= 7)
                            {
                                code = 7;
                                exceptions[cursor++] = (unsigned char)exponent;
                            }
                            const int shift = j * 8 + lane;
                            p0 |= (code & 1) << shift;
                            p1 |= ((code >> 1) & 1) << shift;
                            p2 |= (code >> 2) << shift;
                        }
                    }
                    *maps++ = p0;
                    *maps++ = p1;
                    *maps++ = p2;
                    mantissa += 32;
                }
                *offsets++ = start;
                *offsets++ = relative;
            }
        }
        base = first;
        return 0;
    }

    Gemm_cuda::Storage Gemm_cuda::pipeline_storage(const Option& opt) const
    {
        if (opt.use_bf16_storage)
        {
            if (opt.use_weight_zipserv && !constantA && constantB && !transA && transB && !output_transpose
                && constantN % 8 == 0 && constantK % 8 == 0 && (size_t)constantN * constantK >= 32768)
                return WeightZipServ;
            return WeightBF16;
        }

        // Option enables FP16 storage by default and Net clears fp16_packed.
        // Only opt into FP16 matrix storage for an explicit pack1 pipeline.
        if (opt.use_fp16_storage && !opt.use_packing_layout && !opt.use_fp16_packed)
            return WeightFP16;
        return WeightFP32;
    }

    int Gemm_cuda::prepare_weights(Storage storage) const
    {
        if (storage == weight_storage)
            return 0;
        const bool bf16 = storage == WeightBF16 || storage == WeightZipServ;
        const bool same_format = bf16 && (weight_storage == WeightBF16 || weight_storage == WeightZipServ);
        if (weight_storage != Unprepared && ((A_data.empty() && B_data.empty()) || (!same_format && (A_data.elemsize == 2u || B_data.elemsize == 2u))))
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  weight storage changed, reload the model");
            return -1;
        }

        const bool narrow = storage != WeightFP32;
        int base = -1;
        CudaMat A;
        CudaMat B;
        int ret = 0;
        if (constantA)
            ret = gemm_cuda_upload(A_data, A, "A", narrow, bf16);
        if (storage == WeightZipServ)
        {
            if (B_data.empty() || B_data.w != constantK || B_data.h != constantN)
            {
                NCNN_LOGE("  *  CUDA Gemm load_model failed  incompatible ZipServ weight dimensions");
                return -1;
            }
            Mat packed;
            ret = gemm_pack_zipserv(B_data, packed, base);
            if (ret == 0 && !packed.empty())
                ret = gemm_cuda_upload(packed, B, "ZipServ B", false, false, 1u);
        }
        // A non-beneficial pack leaves base negative and uploads ordinary BF16.
        if (ret == 0 && constantB && base < 0)
            ret = gemm_cuda_upload(B_data, B, "B", narrow, bf16);
        if (ret != 0)
            return ret;

        model_A = A;
        model_B = B;
        weight_storage = storage;
        zipserv_base = base;
        return 0;
    }

    int Gemm_cuda::create_pipeline(const Option& opt)
    {
#if NCNN_WEIGHT_QUANT
        if (quantize_term >= 400)
        {
            if (weight_storage != WeightQuantized)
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
            if (!opt.use_int8_inference || weight_storage != WeightINT8)
            {
                NCNN_LOGE("  *  CUDA Gemm create_pipeline failed  INT8 inference disabled or weights missing");
                return -1;
            }
            return 0;
        }
#endif // NCNN_INT8
        if (!constantA && !constantB)
            return 0;

        const int ret = prepare_weights(pipeline_storage(opt));
        if (ret != 0)
            return ret;
        A_data.release();
        B_data.release();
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
                            int M, int N, int K, int broadcast, int base, const Option& opt) const
    {
        // Model quantization takes precedence over the activation storage type.
#if NCNN_WEIGHT_QUANT
        if (quantize_term >= 400)
            return gemm_cuda_weight_quantized(A, B, C, output, model_scales, model_input_scales, quant,
                                              M, N, K, transA, output_transpose, broadcast, alpha, beta, quantize_term, opt);
#endif // NCNN_WEIGHT_QUANT
#if NCNN_INT8
        if (quantize_term == 2)
            return gemm_cuda_int8(A, B, C, output, M, N, K, transA, transB, output_transpose,
                                  broadcast, alpha, beta, B_data_int8_scale, opt);
#endif // NCNN_INT8

        if (base >= 0)
            return gemm_cuda_zipserv(A, B, C, output, M, N, K, base, broadcast, alpha, beta, opt);

        return gemm_cuda(A, B, C, output, M, N, K, transA, transB, output_transpose, broadcast, alpha, beta, opt);
    }

    int Gemm_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const
    {
        return run(&input_blob, 1, output_blob, opt);
    }

    int Gemm_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const
    {
        if (output_blobs.empty())
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  no output slot");
            return -1;
        }
        return run(input_blobs.data(), input_blobs.size(), output_blobs[0], opt);
    }

    int Gemm_cuda::run(const CudaMat* inputs, size_t input_count, CudaMat& output, const Option& opt) const
    {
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

        // Direct layer calls can omit create_pipeline. Cache the upload
        // under a lock and retain a snapshot for concurrent forward calls.
        CudaMat direct_A;
        CudaMat direct_B;
        const bool direct = !A_data.empty() || !B_data.empty();
        Storage storage;
        int base;
        if (direct)
        {
            MutexLockGuard guard(weight_mutex);
            storage = pipeline_storage(opt);
            const int ret = prepare_weights(storage);
            if (ret != 0)
            {
                NCNN_LOGE("  *  CUDA Gemm forward failed  prepare_weights returned %d", ret);
                return ret;
            }
            direct_A = model_A;
            direct_B = model_B;
            base = zipserv_base;
        }
        else
        {
            storage = weight_storage;
            base = zipserv_base;
        }

        const CudaMat& A = constantA ? (direct ? direct_A : model_A) : inputs[0];
        const CudaMat& B = constantB ? (direct ? direct_B : model_B) : inputs[!constantA];
        // Use the encoding of this snapshot. The request alone cannot tell
        // whether B was compressed, especially for direct forward calls.
        const bool compressed = base >= 0;
        const bool bf16 = storage == WeightBF16 || storage == WeightZipServ;
        const bool narrow_weights = bf16 || storage == WeightFP16;
        const size_t weight_size = storage == WeightINT8 || storage == WeightQuantized ? 1u : narrow_weights ? 2u : 4u;
        const size_t elemsize = has_dynamic ? input_size : weight_size;
        if ((narrow_weights && input_size == 2u && opt.use_bf16_storage != bf16)
            || !gemm_cuda_valid_matrix(A, constantA ? weight_size : elemsize)
            || (compressed && !gemm_cuda_valid_rows(A))
            || !gemm_cuda_valid_matrix(B, compressed ? 1u : constantB ? weight_size : elemsize))
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  empty matrices or incompatible input storage");
            return -1;
        }

        const int a_rows = A.dims == 3 ? A.c : A.h;
        const int b_rows = B.dims == 3 ? B.c : B.h;
        const int M = transA ? A.w : a_rows;
        const int K = transA ? a_rows : A.w;
        const int N = compressed ? constantN : (transB ? b_rows : B.w);
        const int bK = compressed || storage == WeightQuantized ? constantK : (transB ? B.w : b_rows);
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
            if (storage != WeightINT8 || !opt.use_int8_inference || input_count > (constantC ? 1u : 2u))
            {
                NCNN_LOGE("  *  CUDA Gemm forward failed  missing INT8 weights, disabled INT8 inference or invalid input count");
                return -1;
            }
            if (!gemm_cuda_valid_rows(A) || M > INT_MAX / N)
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
        if (broadcast >= 0 && (!valid_bias || ((quantize_term || compressed) && !gemm_cuda_valid_rows(C))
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
                           && ((!quantize_term && !compressed) || gemm_cuda_valid_rows(output))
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

        // Net may pass global options after masking the precision of this layer.
        // Use the prepared weight type without copying Option on the common path.
        int ret;
        if (narrow_weights && (opt.use_bf16_storage != bf16 || opt.use_fp16_storage != (storage == WeightFP16)))
        {
            Option execution = opt;
            execution.use_bf16_storage = bf16;
            execution.use_fp16_storage = storage == WeightFP16;
            ret = multiply(A, B, C, result, M, N, K, broadcast, base, execution);
        }
        else
        {
            ret = multiply(A, B, C, result, M, N, K, broadcast, base, opt);
        }
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  matrix product returned %d", ret);
            return ret;
        }

        if (!reuse)
            output = result;
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d",
                  output.w, output.h, output.d, output.c, output.dims);
        NCNN_LOGE("  *  CUDA Gemm forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
