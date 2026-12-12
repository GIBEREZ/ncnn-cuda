// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "packing_cuda.h"

#if NCNN_CUDA

#ifndef NCNN_PACKING_CUDA_DEBUG
#define NCNN_PACKING_CUDA_DEBUG 0
#endif

namespace ncnn {

    Packing_cuda::Packing_cuda()
    {
        one_blob_only = true;
        support_inplace = false;
        support_packing = true;
        support_cuda = false;
    }

    int Packing_cuda::load_param(const ParamDict& pd)
    {
        const int ret = Packing::load_param(pd);
        if (ret != 0)
            return ret;

        const bool from_fp32 = cast_type_from == 0 || cast_type_from == 1;
        const bool to_fp32 = cast_type_to == 0 || cast_type_to == 1;
        support_cuda = from_fp32 && to_fp32;
        return 0;
    }

    int Packing_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& /*opt*/) const
    {
#if NCNN_PACKING_CUDA_DEBUG
        const int in_elempack = input_blob.elemsize >= 4u ? (int)(input_blob.elemsize / 4u) : 0;
        NCNN_LOGE("  *  Running CUDA Packing forward  out_elempack=%d use_padding=%d in_elempack=%d", out_elempack, use_padding, in_elempack);
#endif

        const int ret = packing_cuda(input_blob, output_blob, out_elempack, use_padding != 0);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Packing forward failed  ret=%d", ret);
            return ret;
        }

        if (output_blob.empty() || output_blob.gpu_data == nullptr)
        {
            NCNN_LOGE("  *  CUDA Packing forward failed  output blob is empty");
            return -100;
        }

#if NCNN_PACKING_CUDA_DEBUG
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Packing forward done");
#endif
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
