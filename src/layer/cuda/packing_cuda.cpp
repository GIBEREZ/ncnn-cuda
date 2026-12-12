// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "packing_cuda.h"

#if NCNN_CUDA

#include <limits.h>

namespace ncnn {

    Packing_cuda::Packing_cuda()
    {
        one_blob_only = true;
        support_inplace = false;
        support_packing = true;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Packing_cuda::load_param(const ParamDict& pd)
    {
        const int ret = Packing::load_param(pd);
        if (ret != 0)
            return ret;

        // Repacking preserves the scalar type. A requested cast requires a separate conversion.
        const int type = cast_type_from ? cast_type_from : cast_type_to;
        support_cuda = (type == 0 || type == 1 || type == 2 || type == 5)
                       && (!cast_type_to || cast_type_to == type);
        support_fp16_storage = support_cuda && (type == 0 || type == 2);
        support_bf16_storage = support_cuda && (type == 0 || type == 5);
        return 0;
    }

    int Packing_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const
    {
        // CudaMat stores the packed byte size. Auto mode distinguishes FP32 pack1/4
        // (4/16 bytes) from FP16 and BF16 pack1/4 (2/8 bytes).
        const int type = cast_type_from ? cast_type_from : cast_type_to;
        const bool storage16 = (support_fp16_storage && opt.use_fp16_storage)
                               || (support_bf16_storage && opt.use_bf16_storage);
        const bool use16 = type == 2 || type == 5
                           || (type == 0 && storage16 && (input_blob.elemsize == 2u || input_blob.elemsize == 8u));
        const size_t lane_size = use16 ? 2u : 4u;
        const int in_elempack = (int)(input_blob.elemsize / lane_size);
        NCNN_LOGE("  *  Running CUDA Packing forward  out_elempack=%d use_padding=%d in_elempack=%d", out_elempack, use_padding, in_elempack);
        if (input_blob.empty() || !input_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Packing forward failed  input blob is empty");
            return -100;
        }
        const int dims = input_blob.dims;
        if (!support_cuda || (use16 && !storage16) || input_blob.elemsize % lane_size != 0
            || in_elempack <= 0 || out_elempack <= 0 || dims < 1 || dims > 4)
        {
            NCNN_LOGE("  *  CUDA Packing forward failed  unsupported dims=%d elemsize=%zu pack=%d cast=%d to %d",
                      dims, input_blob.elemsize, out_elempack, cast_type_from, cast_type_to);
            return -1;
        }

        const int extent = dims == 1 ? input_blob.w : dims == 2 ? input_blob.h : input_blob.c;
        const size_t lanes = (size_t)extent * in_elempack;
        if (in_elempack == out_elempack || (!use_padding && lanes % out_elempack != 0))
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
            const size_t out_elemsize = lane_size * out_elempack;
            const int outw = dims == 1 ? out_extent : input_blob.w;
            const int outh = dims == 2 ? out_extent : input_blob.h;
            const int outc = dims >= 3 ? out_extent : input_blob.c;
            const bool reuse = output_blob.dims == dims && output_blob.w == outw && output_blob.h == outh
                               && output_blob.d == input_blob.d && output_blob.c == outc && output_blob.elemsize == out_elemsize
                               && output_blob.allocator == opt.blob_cudaallocator && output_blob.gpu_data
                               && output_blob.gpu_data != input_blob.gpu_data;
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

            const int ret = packing_cuda(input_blob, output, in_elempack, out_elempack);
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
