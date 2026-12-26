// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "lrn_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    static bool lrn_cuda_valid(const CudaMat& blob, const Option& opt)
    {
        return !blob.empty() && blob.gpu_data && blob.cstep >= (size_t)blob.w * blob.h * blob.d
               && (blob.elemsize == sizeof(float) || (blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage)));
    }

    static bool lrn_cuda_shapes_match(const CudaMat& a, const CudaMat& b)
    {
        return !b.empty() && b.gpu_data
               && b.dims == a.dims
               && b.w == a.w
               && b.h == a.h
               && b.d == a.d
               && b.c == a.c
               && b.elemsize == a.elemsize
               && b.cstep == a.cstep;
    }

    LRN_cuda::LRN_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int LRN_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA LRN forward  region_type=%d local_size=%d alpha=%.6f beta=%.6f bias=%.6f",
                  region_type, local_size, alpha, beta, bias);

        if (!lrn_cuda_valid(input_blob, opt))
        {
            NCNN_LOGE("  *  CUDA LRN forward failed  expected a valid FP32, FP16 or BF16 tensor with matching storage options");
            return -1;
        }

        if (region_type != NormRegion_ACROSS_CHANNELS && region_type != NormRegion_WITHIN_CHANNEL)
        {
            NCNN_LOGE("  *  CUDA LRN forward failed  unsupported region_type=%d", region_type);
            return -1;
        }

        if (local_size <= 0)
        {
            NCNN_LOGE("  *  CUDA LRN forward failed  local_size=%d", local_size);
            return -1;
        }

        if (!lrn_cuda_shapes_match(input_blob, output_blob))
        {
            output_blob.release();
            output_blob.create_like(input_blob, opt.blob_cudaallocator);
        }

        if (!lrn_cuda_shapes_match(input_blob, output_blob))
        {
            NCNN_LOGE("  *  CUDA LRN forward failed  output allocation failed");
            return -100;
        }

        const int ret = lrn_cuda(input_blob, output_blob, region_type, local_size, alpha, beta, bias, "forward", cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA LRN forward failed  lrn_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d",
                  output_blob.w, output_blob.h, output_blob.d,
                  output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA LRN forward done");
        return 0;
    }

    int LRN_cuda::forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA LRN inplace  region_type=%d local_size=%d alpha=%.6f beta=%.6f bias=%.6f",
                  region_type, local_size, alpha, beta, bias);

        if (!lrn_cuda_valid(input_blob, opt))
        {
            NCNN_LOGE("  *  CUDA LRN inplace failed  expected a valid FP32, FP16 or BF16 tensor with matching storage options");
            return -1;
        }

        if (region_type != NormRegion_ACROSS_CHANNELS && region_type != NormRegion_WITHIN_CHANNEL)
        {
            NCNN_LOGE("  *  CUDA LRN inplace failed  unsupported region_type=%d", region_type);
            return -1;
        }

        if (local_size <= 0)
        {
            NCNN_LOGE("  *  CUDA LRN inplace failed  local_size=%d", local_size);
            return -1;
        }

        const int ret = lrn_cuda(input_blob, input_blob, region_type, local_size, alpha, beta, bias, "inplace", cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA LRN inplace failed  lrn_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d",
                  input_blob.w, input_blob.h, input_blob.d,
                  input_blob.c, input_blob.dims);
        NCNN_LOGE("  *  CUDA LRN inplace done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
