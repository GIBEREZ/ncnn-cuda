// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "eltwise_cuda.h"

#if NCNN_CUDA

#ifndef NCNN_ELTWISE_CUDA_DEBUG
#define NCNN_ELTWISE_CUDA_DEBUG 0
#endif

namespace ncnn {

    Eltwise_cuda::Eltwise_cuda()
    {
        support_cuda = true;
    }

    int Eltwise_cuda::forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& opt) const
    {
#if NCNN_ELTWISE_CUDA_DEBUG
        NCNN_LOGE("  *  Running CUDA Eltwise forward  op_type=%d input_count=%d coeff_count=%d", op_type, (int)bottom_blobs.size(), coeffs.w);
#endif

        if (bottom_blobs.size() < 2)
        {
            NCNN_LOGE("  *  CUDA Eltwise forward error: at least two inputs are required");
            return -1;
        }

        if (top_blobs.empty())
        {
            NCNN_LOGE("  *  CUDA Eltwise forward error: output blob storage is empty");
            return -1;
        }

        if (coeffs.w != 0 && coeffs.w != (int)bottom_blobs.size())
        {
            NCNN_LOGE("  *  CUDA Eltwise forward error: coefficient count %d does not match input count %d", coeffs.w, (int)bottom_blobs.size());
            return -1;
        }

        const int ret = eltwise_cuda(bottom_blobs, top_blobs[0], op_type, coeffs, opt.blob_cudaallocator);
        if (ret == -100)
        {
            NCNN_LOGE("  *  CUDA Eltwise forward error: output allocation failed");
            return ret;
        }
        if (ret == -2)
        {
            NCNN_LOGE("  *  CUDA Eltwise forward error: kernel launch failed");
            return -1;
        }
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Eltwise forward error: invalid input, output, or parameter");
            return ret;
        }

#if NCNN_ELTWISE_CUDA_DEBUG
        const CudaMat& top_blob = top_blobs[0];
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", top_blob.w, top_blob.h, top_blob.d, top_blob.c, top_blob.dims);
        NCNN_LOGE("  *  CUDA Eltwise forward done");
#endif

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
