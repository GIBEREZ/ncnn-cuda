// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "argmax_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    ArgMax_cuda::ArgMax_cuda()
    {
        one_blob_only = true;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
#if NCNN_INT8
        support_int8_storage = true;
#endif
    }

    int ArgMax_cuda::load_param(const ParamDict& pd)
    {
        out_max_val = pd.get(0, 0);
        topk = pd.get(1, 1);

        return 0;
    }

    int ArgMax_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA ArgMax forward  topk=%d out_max_val=%d", topk, out_max_val);
        if (input_blob.empty() || !input_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA ArgMax forward failed  input_blob is empty");
            return -100;
        }

        const int count = input_blob.w * input_blob.h * input_blob.d * input_blob.c;
        if (topk <= 0 || topk > count)
        {
            NCNN_LOGE("  *  CUDA ArgMax forward failed  expected 1 <= topk <= %d, got topk=%d", count, topk);
            return -1;
        }

        output_blob.create(topk, out_max_val ? 2 : 1, sizeof(float), opt.blob_cudaallocator);
        if (output_blob.empty() || !output_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA ArgMax forward failed  output allocation failed");
            return -100;
        }

        const int ret = argmax_cuda(input_blob, output_blob, topk, out_max_val, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA ArgMax forward failed  argmax_cuda returned %d", ret);
            return ret;
        }
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA ArgMax forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
