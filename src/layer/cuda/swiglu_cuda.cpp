// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "swiglu_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    SwiGLU_cuda::SwiGLU_cuda()
    {
        one_blob_only = false;
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int SwiGLU_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA SwiGLU forward  sigmoid_scale=%.4f up_offset=%.4f activation_limit=%.4f", sigmoid_scale, up_offset, activation_limit);

        if (input_blobs.size() != 2)
        {
            NCNN_LOGE("  *  CUDA SwiGLU forward failed  expected 2 inputs, got %zu", input_blobs.size());
            return -1;
        }

        const CudaMat& gate = input_blobs[0];
        const CudaMat& up = input_blobs[1];
        if (gate.empty() || up.empty() || !gate.gpu_data || !up.gpu_data
            || gate.dims < 1 || gate.dims > 4
            || gate.elemsize != up.elemsize
            || (gate.elemsize != sizeof(float) && !(gate.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage))))
        {
            NCNN_LOGE("  *  CUDA SwiGLU forward failed  expected non-empty tensors with matching FP32, FP16 or BF16 storage");
            return -1;
        }

        if (gate.dims != up.dims || gate.w != up.w || gate.h != up.h || gate.d != up.d || gate.c != up.c)
        {
            NCNN_LOGE("  *  CUDA SwiGLU forward failed  gate and up shapes must match");
            return -1;
        }

        if (output_blobs.empty())
            output_blobs.resize(1);

        CudaMat& output_blob = output_blobs[0];
        const bool output_matches = !output_blob.empty() && output_blob.gpu_data
                                    && output_blob.dims == gate.dims
                                    && output_blob.w == gate.w
                                    && output_blob.h == gate.h
                                    && output_blob.d == gate.d
                                    && output_blob.c == gate.c
                                    && output_blob.elemsize == gate.elemsize;
        if (!output_matches)
        {
            output_blob.release();
            output_blob.create_like(gate, opt.blob_cudaallocator);
        }
        if (output_blob.empty() || !output_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA SwiGLU forward failed  cannot allocate output tensor");
            return -100;
        }

        const int ret = swiglu_cuda(gate, up, output_blob, sigmoid_scale, up_offset, activation_limit, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA SwiGLU forward failed  swiglu_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA SwiGLU forward done");

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
