// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "cast_cuda.h"

#if NCNN_CUDA

#include <stdint.h>

namespace ncnn {

    Cast_cuda::Cast_cuda()
    {
        one_blob_only = true;
        support_cuda = true;
    }

    int Cast_cuda::load_param(const ParamDict& pd)
    {
        type_from = pd.get(0, 0);
        type_to = pd.get(1, 0);

        support_cuda = type_from >= 1 && type_from <= 4 && type_to >= 1 && type_to <= 4
                       && (type_from == type_to || type_from == 1 || type_to == 1);
        support_fp16_storage = support_cuda && (type_from == 2 || type_to == 2);
        support_bf16_storage = support_cuda && (type_from == 4 || type_to == 4);
        support_int8_storage = support_cuda && (type_from == 3 || type_to == 3);

        return 0;
    }

    static bool cast_reusable_output(const CudaMat& input, const CudaMat& output, size_t elemsize, CudaAllocator* allocator)
    {
        // CudaMat::create always releases its old storage. Keep only an
        // independently owned output with the same layout and allocator.
        if (!output.gpu_data || output.dims != input.dims || output.w != input.w || output.h != input.h
            || output.d != input.d || output.c != input.c || output.elemsize != elemsize || output.allocator != allocator
            || !output.refcount || NCNN_XADD(output.refcount, 0) != 1)
            return false;

        const size_t stride = alignSize((size_t)input.w * input.h * input.d * elemsize, 16);
        if (output.cstep != stride / elemsize || output.alloc_bytes < stride * input.c)
            return false;

        const uintptr_t src = (uintptr_t)input.gpu_data;
        const uintptr_t dst = (uintptr_t)output.gpu_data;
        return src <= dst ? dst - src >= input.alloc_bytes : src - dst >= output.alloc_bytes;
    }

    int Cast_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Cast forward  type_from=%d type_to=%d", type_from, type_to);
        if (input_blob.empty() || !input_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Cast forward failed  input_blob is empty");
            return -100;
        }

        const size_t element_sizes[] = {0, 4, 2, 1, 2};
        if (type_from < 1 || type_from > 4 || type_to < 1 || type_to > 4 || input_blob.elemsize != element_sizes[type_from])
        {
            NCNN_LOGE("  *  CUDA Cast forward failed  invalid types %d to %d or input element size %zu", type_from, type_to, input_blob.elemsize);
            return -1;
        }

        if (type_from == type_to)
        {
            output_blob = input_blob;
        }
        else
        {
            const size_t elemsize = element_sizes[type_to];
            const bool reuse = cast_reusable_output(input_blob, output_blob, elemsize, opt.blob_cudaallocator);
            CudaMat allocated;
            CudaMat& output = reuse ? output_blob : allocated;
            if (!reuse)
            {
                if (input_blob.dims == 1)
                    output.create(input_blob.w, elemsize, opt.blob_cudaallocator);
                else if (input_blob.dims == 2)
                    output.create(input_blob.w, input_blob.h, elemsize, opt.blob_cudaallocator);
                else if (input_blob.dims == 3)
                    output.create(input_blob.w, input_blob.h, input_blob.c, elemsize, opt.blob_cudaallocator);
                else if (input_blob.dims == 4)
                    output.create(input_blob.w, input_blob.h, input_blob.d, input_blob.c, elemsize, opt.blob_cudaallocator);
                else
                {
                    NCNN_LOGE("  *  CUDA Cast forward failed  unsupported rank %d", input_blob.dims);
                    return -1;
                }
                if (output.empty() || !output.gpu_data)
                {
                    NCNN_LOGE("  *  CUDA Cast forward failed  output allocation failed");
                    return -100;
                }
            }

            const int ret = cast_cuda(input_blob, output, type_from, type_to, cmd, opt);
            if (ret != 0)
            {
                NCNN_LOGE("  *  CUDA Cast forward failed  cast_cuda returned %d", ret);
                return ret;
            }
            if (!reuse)
                output_blob = output;
        }
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Cast forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
