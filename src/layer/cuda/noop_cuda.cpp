// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "noop_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    Noop_cuda::Noop_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_int8_storage = true;
    }

    int Noop_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Noop forward  input_count=%d output_count=%d", (int)input_blobs.size(), (int)output_blobs.size());

        if (output_blobs.size() > input_blobs.size())
        {
            NCNN_LOGE("  *  CUDA Noop forward failed  output count exceeds input count");
            return -1;
        }

        for (size_t i = 0; i < output_blobs.size(); i++)
        {
            if (input_blobs[i].empty() || !input_blobs[i].gpu_data)
            {
                NCNN_LOGE("  *  CUDA Noop forward failed  input_blobs[%zu] is empty", i);
                return -100;
            }
            output_blobs[i] = input_blobs[i];

            NCNN_LOGE("  *  forward output_blob[%d] w=%d,h=%d,d=%d,c=%d,dims=%d", (int)i, output_blobs[i].w, output_blobs[i].h, output_blobs[i].d, output_blobs[i].c, output_blobs[i].dims);
        }

        NCNN_LOGE("  *  CUDA Noop forward done");
        return 0;
    }

    int Noop_cuda::forward_inplace(std::vector<CudaMat>& input_blobs, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Noop inplace  blob_count=%d", (int)input_blobs.size());
        for (size_t i = 0; i < input_blobs.size(); i++)
        {
            if (input_blobs[i].empty() || !input_blobs[i].gpu_data)
            {
                NCNN_LOGE("  *  CUDA Noop inplace failed  input_blobs[%zu] is empty", i);
                return -100;
            }
            NCNN_LOGE("  *  inplace output_blob[%d] w=%d,h=%d,d=%d,c=%d,dims=%d", (int)i, input_blobs[i].w, input_blobs[i].h, input_blobs[i].d, input_blobs[i].c, input_blobs[i].dims);
        }
        NCNN_LOGE("  *  CUDA Noop inplace done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
