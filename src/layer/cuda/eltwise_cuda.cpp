// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "eltwise_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    Eltwise_cuda::Eltwise_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Eltwise_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Eltwise forward  op_type=%d input_count=%d coeff_count=%d", op_type, (int)input_blobs.size(), coeffs.w);

        if (input_blobs.size() < 2)
        {
            NCNN_LOGE("  *  CUDA Eltwise forward failed  at least two inputs are required");
            return -1;
        }

        if (output_blobs.empty())
        {
            NCNN_LOGE("  *  CUDA Eltwise forward failed  output blob storage is empty");
            return -1;
        }

        if (coeffs.w != 0 && coeffs.w != (int)input_blobs.size())
        {
            NCNN_LOGE("  *  CUDA Eltwise forward failed  coefficient count %d does not match input count %d", coeffs.w, (int)input_blobs.size());
            return -1;
        }

        const int ret = eltwise_cuda(input_blobs, output_blobs[0], op_type, coeffs, opt);
        if (ret == -100 || (ret == 0 && output_blobs[0].empty()))
        {
            NCNN_LOGE("  *  CUDA Eltwise forward failed  output or workspace allocation failed");
            return -100;
        }
        if (ret == -2)
        {
            NCNN_LOGE("  *  CUDA Eltwise forward failed  kernel launch failed");
            return -1;
        }
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Eltwise forward failed  invalid input, output, or parameter");
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blobs[0].w, output_blobs[0].h, output_blobs[0].d, output_blobs[0].c, output_blobs[0].dims);
        NCNN_LOGE("  *  CUDA Eltwise forward done");

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
