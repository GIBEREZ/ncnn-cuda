// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "lrn_cuda.h"

#if NCNN_CUDA

#ifndef NCNN_LRN_CUDA_DEBUG
#define NCNN_LRN_CUDA_DEBUG 0
#endif

#if NCNN_LRN_CUDA_DEBUG
#define LRN_CUDA_DEBUG_LOG(...) NCNN_LOGE(__VA_ARGS__)
#else
#define LRN_CUDA_DEBUG_LOG(...) ((void)0)
#endif

namespace ncnn {

    static bool lrn_cuda_valid(const CudaMat& blob)
    {
        return !blob.empty() && blob.gpu_data && blob.elemsize == sizeof(float);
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
    }

    int LRN_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& /*opt*/) const
    {
        LRN_CUDA_DEBUG_LOG("  *  Running CUDA LRN forward  region_type=%d local_size=%d alpha=%.6f beta=%.6f bias=%.6f",
                           region_type, local_size, alpha, beta, bias);

        if (!lrn_cuda_valid(input_blob))
        {
            LRN_CUDA_ERROR_LOG("  *  CUDA LRN forward failed: input must be a non-empty FP32 CudaMat");
            return -1;
        }

        if (region_type != NormRegion_ACROSS_CHANNELS && region_type != NormRegion_WITHIN_CHANNEL)
        {
            LRN_CUDA_ERROR_LOG("  *  CUDA LRN forward failed: unsupported region_type=%d", region_type);
            return -1;
        }

        if (local_size <= 0)
        {
            LRN_CUDA_ERROR_LOG("  *  CUDA LRN forward failed: local_size=%d", local_size);
            return -1;
        }

        if (!lrn_cuda_shapes_match(input_blob, output_blob))
        {
            output_blob.release();
            output_blob.create_like(input_blob);
        }

        if (!lrn_cuda_valid(output_blob))
        {
            LRN_CUDA_ERROR_LOG("  *  CUDA LRN forward failed: output allocation failed");
            return -100;
        }

        const int ret = lrn_cuda(input_blob, output_blob,
                                 region_type, local_size, alpha, beta, bias, "forward");
        if (ret != 0)
            return ret;

        LRN_CUDA_DEBUG_LOG("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d",
                           output_blob.w, output_blob.h, output_blob.d,
                           output_blob.c, output_blob.dims);
        LRN_CUDA_DEBUG_LOG("  *  CUDA LRN forward done");
        return 0;
    }

    int LRN_cuda::forward_inplace(CudaMat& bottom_top_blob, const Option& /*opt*/) const
    {
        LRN_CUDA_DEBUG_LOG("  *  Running CUDA LRN inplace  region_type=%d local_size=%d alpha=%.6f beta=%.6f bias=%.6f",
                           region_type, local_size, alpha, beta, bias);

        if (!lrn_cuda_valid(bottom_top_blob))
        {
            LRN_CUDA_ERROR_LOG("  *  CUDA LRN inplace failed: input must be a non-empty FP32 CudaMat");
            return -1;
        }

        if (region_type != NormRegion_ACROSS_CHANNELS && region_type != NormRegion_WITHIN_CHANNEL)
        {
            LRN_CUDA_ERROR_LOG("  *  CUDA LRN inplace failed: unsupported region_type=%d", region_type);
            return -1;
        }

        if (local_size <= 0)
        {
            LRN_CUDA_ERROR_LOG("  *  CUDA LRN inplace failed: local_size=%d", local_size);
            return -1;
        }

        const int ret = lrn_cuda(bottom_top_blob, bottom_top_blob,
                                 region_type, local_size, alpha, beta, bias, "inplace");
        if (ret != 0)
            return ret;

        LRN_CUDA_DEBUG_LOG("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d",
                           bottom_top_blob.w, bottom_top_blob.h, bottom_top_blob.d,
                           bottom_top_blob.c, bottom_top_blob.dims);
        LRN_CUDA_DEBUG_LOG("  *  CUDA LRN inplace done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
