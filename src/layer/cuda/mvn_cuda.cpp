// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "mvn_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    MVN_cuda::MVN_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int MVN_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA MVN forward  normalize_variance=%d across_channels=%d eps=%g", normalize_variance, across_channels, eps);
        if (input_blob.empty())
        {
            NCNN_LOGE("  *  CUDA MVN forward failed  input_blob is empty");
            return -100;
        }
        if (input_blob.elemsize != 4u
            && !(input_blob.elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage)))
        {
            NCNN_LOGE("  *  CUDA MVN forward failed  invalid storage or precision options");
            return -1;
        }

        if (input_blob.dims == 4)
            output_blob.create_like(input_blob, opt.blob_cudaallocator);
        else
            output_blob.create(input_blob.w, input_blob.h, input_blob.c, input_blob.elemsize, opt.blob_cudaallocator);
        if (output_blob.empty())
        {
            NCNN_LOGE("  *  CUDA MVN forward failed  output allocation failed");
            return -100;
        }
        const int ret = mvn_cuda(input_blob, output_blob, normalize_variance != 0, across_channels != 0, eps, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA MVN forward failed  mvn_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA MVN forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
