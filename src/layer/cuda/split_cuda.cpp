// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "split_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    Split_cuda::Split_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_int8_storage = true;
    }

    int Split_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Split forward  outputs=%zu", output_blobs.size());
        if (input_blobs.empty() || input_blobs[0].empty() || !input_blobs[0].gpu_data)
        {
            NCNN_LOGE("  *  CUDA Split forward failed  missing or empty input");
            return -1;
        }
        const CudaMat& input_blob = input_blobs[0];
        for (size_t i = 0; i < output_blobs.size(); i++)
        {
            output_blobs[i] = input_blob;
            NCNN_LOGE("  *  forward output_blob[%zu] w=%d,h=%d,d=%d,c=%d,dims=%d", i, output_blobs[i].w, output_blobs[i].h, output_blobs[i].d, output_blobs[i].c, output_blobs[i].dims);
        }

        NCNN_LOGE("  *  CUDA Split forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
