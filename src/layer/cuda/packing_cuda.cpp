// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "packing_cuda.h"

#if NCNN_CUDA

#include <limits.h>
#include <stdint.h>

namespace ncnn {

    Packing_cuda::Packing_cuda()
    {
        one_blob_only = true;
        support_inplace = false;
        support_packing = true;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_int8_storage = true;
    }

    static bool packing_float_type(int type)
    {
        return type == 0 || type == 1 || type == 2 || type == 5;
    }

    int Packing_cuda::load_param(const ParamDict& pd)
    {
        const int ret = Packing::load_param(pd);
        if (ret != 0)
            return ret;

        const bool automatic = !cast_type_from && !cast_type_to;
        // Type 4 denotes INT8 in Packing. This layer moves bytes without a scale.
        support_int8_storage = (cast_type_from == 0 || cast_type_from == 4)
                               && (cast_type_to == 0 || cast_type_to == 4);
        support_cuda = support_int8_storage || (packing_float_type(cast_type_from) && packing_float_type(cast_type_to));
        support_fp16_storage = support_cuda && (automatic || cast_type_from == 2 || cast_type_to == 2);
        support_bf16_storage = support_cuda && (automatic || cast_type_from == 5 || cast_type_to == 5);
        return 0;
    }

    static bool packing_valid_view(const CudaMat& m)
    {
        if (m.w <= 0 || m.h <= 0 || m.d <= 0 || m.c <= 0 || !m.elemsize
            || (m.dims < 2 && m.h != 1) || (m.dims < 3 && m.c != 1) || (m.dims < 4 && m.d != 1))
            return false;

        const uint64_t area = (uint64_t)m.w * m.h;
        if (area > INT_MAX)
            return false;
        const uint64_t plane = area * m.d;
        if (plane > INT_MAX || plane * m.c > INT_MAX || (m.c > 1 && m.cstep < plane))
            return false;

        // Normal CudaMat allocations fit an int element count. Validate the
        // final logical element without divisions or requiring trailing padding.
        if (m.cstep <= INT_MAX && m.elemsize <= UINT_MAX)
        {
            const uint64_t span = (uint64_t)(m.c - 1) * m.cstep + plane;
            if (span <= INT_MAX)
                return span * m.elemsize <= m.alloc_bytes;
        }

        // Avoid overflow for external views with wider strides or elements.
        const size_t capacity = m.alloc_bytes / m.elemsize;
        return plane <= capacity && (m.c == 1 || m.cstep <= (capacity - plane) / (m.c - 1));
    }

    int Packing_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        // CudaMat stores only the packed byte size. A single byte is unambiguous.
        // Packed INT8 inputs use type 4 so pack4 cannot be mistaken for FP32.
        // An omitted endpoint inherits its peer, preserving the same-type auto path.
        const int type_from = cast_type_from ? cast_type_from : cast_type_to;
        const int type_to = cast_type_to ? cast_type_to : type_from;
        const bool cast = type_from != type_to;
        const bool storage16 = (support_fp16_storage && opt.use_fp16_storage)
                               || (support_bf16_storage && opt.use_bf16_storage);
        const bool use16 = type_from == 2 || type_from == 5
                           || (type_from == 0 && storage16 && (input_blob.elemsize == 2u || input_blob.elemsize == 8u));
        const bool use8 = type_from == 4 || (type_from == 0 && input_blob.elemsize == 1u);
        const size_t lane_size = use8 ? 1u : use16 ? 2u : 4u;
        const int in_elempack = (int)(input_blob.elemsize / lane_size);
        NCNN_LOGE("  *  Running CUDA Packing forward  out_elempack=%d use_padding=%d in_elempack=%d cast=%d to %d",
                  out_elempack, use_padding, in_elempack, type_from, type_to);
        if (input_blob.empty() || !input_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Packing forward failed  input blob is empty");
            return -100;
        }
        const int dims = input_blob.dims;
        // Explicit conversions choose their own storage. Reject ambiguous pack2
        // inputs instead of interpreting an FP32 scalar as two 16-bit values.
        if (!support_cuda || (!cast && use16 && !storage16) || input_blob.elemsize % lane_size != 0
            || (cast && input_blob.elemsize != lane_size && input_blob.elemsize != 4 * lane_size)
            || in_elempack <= 0 || out_elempack <= 0 || dims < 1 || dims > 4)
        {
            NCNN_LOGE("  *  CUDA Packing forward failed  unsupported dims=%d elemsize=%zu pack=%d cast=%d to %d",
                      dims, input_blob.elemsize, out_elempack, cast_type_from, cast_type_to);
            return -1;
        }

        if (!packing_valid_view(input_blob))
        {
            NCNN_LOGE("  *  CUDA Packing forward failed  invalid input shape, channel stride or storage size");
            return -1;
        }

        const int extent = dims == 1 ? input_blob.w : dims == 2 ? input_blob.h : input_blob.c;
        const size_t lanes = (size_t)extent * in_elempack;
        if ((!cast && in_elempack == out_elempack) || (!use_padding && lanes % out_elempack != 0))
        {
            output_blob = input_blob;
        }
        else
        {
            if (lanes > INT_MAX)
            {
                NCNN_LOGE("  *  CUDA Packing forward failed  packed dimension overflows int");
                return -1;
            }
            const int out_extent = (int)((lanes + out_elempack - 1) / out_elempack);
            const size_t out_lane_size = cast ? (type_to == 1 ? 4u : 2u) : lane_size;
            const size_t out_elemsize = out_lane_size * out_elempack;
            const int outw = dims == 1 ? out_extent : input_blob.w;
            const int outh = dims == 2 ? out_extent : input_blob.h;
            const int outc = dims >= 3 ? out_extent : input_blob.c;
            const bool reuse = output_blob.dims == dims && output_blob.w == outw && output_blob.h == outh
                               && output_blob.d == input_blob.d && output_blob.c == outc && output_blob.elemsize == out_elemsize
                               && output_blob.allocator == opt.blob_cudaallocator && output_blob.gpu_data
                               && output_blob.gpu_data != input_blob.gpu_data && packing_valid_view(output_blob)
                               && output_blob.refcount && NCNN_XADD(output_blob.refcount, 0) == 1;
            CudaMat allocated;
            CudaMat& output = reuse ? output_blob : allocated;
            if (!reuse)
            {
                if (dims == 1)
                    output.create(outw, out_elemsize, opt.blob_cudaallocator);
                else if (dims == 2)
                    output.create(outw, outh, out_elemsize, opt.blob_cudaallocator);
                else if (dims == 3)
                    output.create(outw, outh, outc, out_elemsize, opt.blob_cudaallocator);
                else
                    output.create(outw, outh, input_blob.d, outc, out_elemsize, opt.blob_cudaallocator);
                if (output.empty() || !output.gpu_data)
                {
                    NCNN_LOGE("  *  CUDA Packing forward failed  output allocation failed");
                    return -100;
                }
            }

            const int ret = packing_cuda(input_blob, output, in_elempack, out_elempack, type_from, type_to, cmd, opt);
            if (ret != 0)
            {
                NCNN_LOGE("  *  CUDA Packing forward failed  packing_cuda returned %d", ret);
                return ret;
            }
            if (!reuse)
                output_blob = output;
        }

        if (output_blob.empty() || output_blob.gpu_data == nullptr)
        {
            NCNN_LOGE("  *  CUDA Packing forward failed  output blob is empty");
            return -100;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Packing forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
