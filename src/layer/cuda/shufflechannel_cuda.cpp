// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "shufflechannel_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    ShuffleChannel_cuda::ShuffleChannel_cuda()
    {
        one_blob_only = true;
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_int8_storage = true;
    }

    int ShuffleChannel_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA ShuffleChannel forward  group=%d reverse=%d", group, reverse);

        if (input_blob.empty() || input_blob.gpu_data == nullptr)
        {
            NCNN_LOGE("  *  CUDA ShuffleChannel forward failed  input is empty");
            return -1;
        }
        if (input_blob.elemsize != sizeof(float) && input_blob.elemsize != 1u
            && !(input_blob.elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage)))
        {
            NCNN_LOGE("  *  CUDA ShuffleChannel forward failed  expected FP32, INT8 or enabled FP16/BF16 pack1 input");
            return -1;
        }
        if (group <= 0)
        {
            NCNN_LOGE("  *  CUDA ShuffleChannel forward failed  invalid group=%d", group);
            return -1;
        }

        const int channels = input_blob.c;
        if (channels <= 0 || channels % group != 0)
        {
            NCNN_LOGE("  *  CUDA ShuffleChannel forward failed  channels=%d is not divisible by group=%d", channels, group);
            return -100;
        }

        if (group == 1 || group == channels)
        {
            output_blob = input_blob;
        }
        else
        {
            const bool reuse_output = output_blob.dims == input_blob.dims
                                      && output_blob.w == input_blob.w
                                      && output_blob.h == input_blob.h
                                      && output_blob.d == input_blob.d
                                      && output_blob.c == input_blob.c
                                      && output_blob.elemsize == input_blob.elemsize
                                      && output_blob.allocator == opt.blob_cudaallocator
                                      && output_blob.gpu_data != nullptr
                                      && output_blob.gpu_data != input_blob.gpu_data;
            CudaMat allocated;
            CudaMat& output = reuse_output ? output_blob : allocated;
            if (!reuse_output)
                output.create_like(input_blob, opt.blob_cudaallocator);

            if (output.empty() || output.gpu_data == nullptr)
            {
                NCNN_LOGE("  *  CUDA ShuffleChannel forward failed  output allocation failed");
                return -100;
            }

            const int ret = shufflechannel_cuda(input_blob, output, group, reverse, cmd, opt);
            if (ret != 0)
            {
                NCNN_LOGE("  *  CUDA ShuffleChannel forward failed  shufflechannel_cuda returned %d", ret);
                return ret;
            }
            if (!reuse_output)
                output_blob = output;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d",
                  output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA ShuffleChannel forward done");

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
