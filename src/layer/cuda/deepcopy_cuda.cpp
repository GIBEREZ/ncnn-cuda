// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "deepcopy_cuda.h"

#if NCNN_CUDA

#include <limits.h>

namespace ncnn {

    static bool deepcopy_output_matches(const CudaMat& input_blob, const CudaMat& output_blob)
    {
        return output_blob.dims == input_blob.dims
               && output_blob.w == input_blob.w
               && output_blob.h == input_blob.h
               && output_blob.d == input_blob.d
               && output_blob.c == input_blob.c
               && output_blob.elemsize == input_blob.elemsize
               && output_blob.cstep >= (size_t)input_blob.w * input_blob.h * input_blob.d
               && output_blob.gpu_data != nullptr;
    }

    DeepCopy_cuda::DeepCopy_cuda()
    {
        one_blob_only = true;
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_int8_storage = true;
    }

    int DeepCopy_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA DeepCopy forward");

        if (input_blob.empty() || input_blob.gpu_data == nullptr)
        {
            NCNN_LOGE("  *  CUDA DeepCopy forward failed  input blob is empty");
            return -100;
        }

        if (&input_blob == &output_blob)
        {
            NCNN_LOGE("  *  CUDA DeepCopy forward failed  input and output blob are the same object");
            return -1;
        }

        if (input_blob.dims < 1 || input_blob.dims > 4 || input_blob.elemsize == 0
            || input_blob.w <= 0 || input_blob.h <= 0 || input_blob.d <= 0 || input_blob.c <= 0)
        {
            NCNN_LOGE("  *  CUDA DeepCopy forward failed  invalid shape w=%d,h=%d,d=%d,c=%d,dims=%d elemsize=%zu",
                      input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims, input_blob.elemsize);
            return -1;
        }

        const size_t channel_size = (size_t)input_blob.w * input_blob.h * input_blob.d;
        if (channel_size > (size_t)INT_MAX || input_blob.cstep < channel_size)
        {
            NCNN_LOGE("  *  CUDA DeepCopy forward failed  invalid cstep=%zu for channel_size=%zu",
                      input_blob.cstep, channel_size);
            return -1;
        }

        // A graph binding pins the output once. Any other alias needs its own copy.
        const int refs = output_blob.refcount ? NCNN_XADD(output_blob.refcount, 0) : 0;
        const bool shared = refs > 1 && !(refs == 2 && cmd.is_graph_binding(output_blob));
        if (!deepcopy_output_matches(input_blob, output_blob) || output_blob.gpu_data == input_blob.gpu_data
            || (output_blob.refcount && (output_blob.allocator != opt.blob_cudaallocator || shared)))
        {
            output_blob.create_like(input_blob, opt.blob_cudaallocator);
            if (output_blob.empty() || !output_blob.gpu_data)
            {
                NCNN_LOGE("  *  CUDA DeepCopy forward failed  output allocation failed");
                return -100;
            }
        }

        if (output_blob.gpu_data == input_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA DeepCopy forward failed  input and output storage are not independent");
            return -1;
        }

        const int ret = deepcopy_cuda(input_blob, output_blob, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA DeepCopy forward failed  deepcopy_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA DeepCopy forward done");

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
