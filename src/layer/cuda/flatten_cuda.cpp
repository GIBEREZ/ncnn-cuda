// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "flatten_cuda.h"

#if NCNN_CUDA

#include <limits.h>

namespace ncnn {

    Flatten_cuda::Flatten_cuda()
    {
        one_blob_only = true;
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_int8_storage = true;
    }

    int Flatten_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Flatten forward  dims=%d", input_blob.dims);

        if (input_blob.empty() || input_blob.gpu_data == nullptr)
        {
            NCNN_LOGE("  *  CUDA Flatten forward failed  input blob is empty");
            return -100;
        }

        const size_t elemsize = input_blob.elemsize;
        const bool use16 = elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage);
        if ((elemsize != 1u && elemsize != 4u && !use16) || input_blob.dims < 1 || input_blob.dims > 4)
        {
            NCNN_LOGE("  *  CUDA Flatten forward failed  unsupported dims=%d elemsize=%zu", input_blob.dims, elemsize);
            return -1;
        }

        const size_t channel_size = (size_t)input_blob.w * input_blob.h * input_blob.d;
        const size_t total = channel_size * input_blob.c;
        if (channel_size == 0 || total > INT_MAX)
        {
            NCNN_LOGE("  *  CUDA Flatten forward failed  invalid shape w=%d,h=%d,d=%d,c=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c);
            return -1;
        }

        const size_t out_cstep = alignSize(total * elemsize, 16) / elemsize;
        if (input_blob.c == 1 || input_blob.cstep == channel_size)
        {
            output_blob = input_blob;
            output_blob.dims = 1;
            output_blob.w = (int)total;
            output_blob.h = 1;
            output_blob.d = 1;
            output_blob.c = 1;
            output_blob.cstep = out_cstep;
        }
        else
        {
            if (&output_blob == &input_blob)
            {
                NCNN_LOGE("  *  CUDA Flatten forward failed  removing channel padding requires a distinct output");
                return -1;
            }

            // A previous contiguous forward may still share its output with a live input.
            const bool reuse = output_blob.dims == 1 && output_blob.w == (int)total
                               && output_blob.elemsize == elemsize && output_blob.cstep == out_cstep
                               && output_blob.allocator == opt.blob_cudaallocator && output_blob.gpu_data
                               && output_blob.gpu_data != input_blob.gpu_data
                               && output_blob.refcount && NCNN_XADD(output_blob.refcount, 0) == 1;
            if (!reuse)
                output_blob.create((int)total, elemsize, opt.blob_cudaallocator);
            if (output_blob.empty() || !output_blob.gpu_data)
            {
                NCNN_LOGE("  *  CUDA Flatten forward failed  output allocation failed");
                return -100;
            }

            const int ret = flatten_cuda(input_blob, output_blob, cmd, opt);
            if (ret != 0)
            {
                NCNN_LOGE("  *  CUDA Flatten forward failed  flatten_cuda returned %d", ret);
                return ret;
            }
        }

        if (output_blob.empty() || output_blob.gpu_data == nullptr)
        {
            NCNN_LOGE("  *  CUDA Flatten forward failed  output blob is empty");
            return -100;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Flatten forward done");

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
