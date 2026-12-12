// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "cast_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    Cast_cuda::Cast_cuda()
    {
        one_blob_only = true;
        support_cuda = true;
    }

    int Cast_cuda::load_param(const ParamDict& pd)
    {
        type_from = pd.get(0, 0);
        type_to = pd.get(1, 0);

        support_cuda = type_from >= 1 && type_from <= 4 && type_to >= 1 && type_to <= 4
                       && (type_from == type_to || type_from == 1 || type_to == 1);
        support_fp16_storage = support_cuda && (type_from == 2 || type_to == 2);
        support_bf16_storage = support_cuda && (type_from == 4 || type_to == 4);
        support_int8_storage = support_cuda && (type_from == 3 || type_to == 3);

        return 0;
    }

    int Cast_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Cast forward  type_from=%d type_to=%d", type_from, type_to);
        if (input_blob.empty() || !input_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Cast forward failed  input_blob is empty");
            return -100;
        }

        const size_t element_sizes[] = {0, 4, 2, 1, 2};
        if (type_from < 1 || type_from > 4 || type_to < 1 || type_to > 4 || input_blob.elemsize != element_sizes[type_from])
        {
            NCNN_LOGE("  *  CUDA Cast forward failed  invalid types %d to %d or input element size %zu", type_from, type_to, input_blob.elemsize);
            return -1;
        }

        if (type_from == type_to)
        {
            output_blob = input_blob;
        }
        else
        {
            const size_t elemsize = element_sizes[type_to];
            if (input_blob.dims == 1)
                output_blob.create(input_blob.w, elemsize, opt.blob_cudaallocator);
            else if (input_blob.dims == 2)
                output_blob.create(input_blob.w, input_blob.h, elemsize, opt.blob_cudaallocator);
            else if (input_blob.dims == 3)
                output_blob.create(input_blob.w, input_blob.h, input_blob.c, elemsize, opt.blob_cudaallocator);
            else if (input_blob.dims == 4)
                output_blob.create(input_blob.w, input_blob.h, input_blob.d, input_blob.c, elemsize, opt.blob_cudaallocator);
            else
            {
                NCNN_LOGE("  *  CUDA Cast forward failed  unsupported rank %d", input_blob.dims);
                return -1;
            }
        }
        if (output_blob.empty() || !output_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Cast forward failed  output allocation failed");
            return -100;
        }

        const int ret = type_from == type_to ? 0 : cast_cuda(input_blob, output_blob, type_from, type_to);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Cast forward failed  cast_cuda returned %d", ret);
            return ret;
        }
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Cast forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
