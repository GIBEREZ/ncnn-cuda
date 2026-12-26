// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "glu_cuda.h"

#if NCNN_CUDA
namespace ncnn {

    GLU_cuda::GLU_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int GLU_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA GLU forward  axis=%d", axis);

        const int dims = input_blob.dims;
        if (input_blob.empty() || !input_blob.gpu_data || dims < 1 || dims > 4 || &input_blob == &output_blob)
        {
            NCNN_LOGE("  *  CUDA GLU forward failed  expected a non-empty 1D to 4D input and separate output");
            return -1;
        }

        const size_t elemsize = input_blob.elemsize;
        if (elemsize != 4u && !(elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage)))
        {
            NCNN_LOGE("  *  CUDA GLU forward failed  expected FP32, FP16 or BF16 storage");
            return -1;
        }

        // GLU ignores axis for vectors. The 3D layout has channels but no depth.
        const int positive_axis = dims == 1 ? 0 : axis < 0 ? dims + axis : axis;
        if (positive_axis < 0 || positive_axis >= dims)
        {
            NCNN_LOGE("  *  CUDA GLU forward failed  invalid axis %d for dims=%d", axis, dims);
            return -100;
        }

        const int slot = dims == 3 && positive_axis == 0 ? 3 : dims - 1 - positive_axis;
        int shape[] = {input_blob.w, input_blob.h, input_blob.d, input_blob.c};
        shape[slot] /= 2;
        if (shape[slot] == 0)
        {
            NCNN_LOGE("  *  CUDA GLU forward failed  split axis has fewer than two elements");
            return -100;
        }

        const bool reuse = output_blob.refcount && NCNN_XADD(output_blob.refcount, 0) == 1
                           && output_blob.gpu_data != input_blob.gpu_data && output_blob.allocator == opt.blob_cudaallocator
                           && output_blob.dims == dims && output_blob.elemsize == elemsize
                           && output_blob.w == shape[0] && output_blob.h == shape[1]
                           && output_blob.d == shape[2] && output_blob.c == shape[3];
        if (!reuse)
        {
            if (dims == 1)
                output_blob.create(shape[0], elemsize, opt.blob_cudaallocator);
            else if (dims == 2)
                output_blob.create(shape[0], shape[1], elemsize, opt.blob_cudaallocator);
            else if (dims == 3)
                output_blob.create(shape[0], shape[1], shape[3], elemsize, opt.blob_cudaallocator);
            else
                output_blob.create(shape[0], shape[1], shape[2], shape[3], elemsize, opt.blob_cudaallocator);
        }
        if (output_blob.empty() || !output_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA GLU forward failed  output allocation failed");
            return -100;
        }

        const int ret = glu_cuda(input_blob, output_blob, slot, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA GLU forward failed  glu_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA GLU forward done");
        return 0;
    }

} // namespace ncnn
#endif // NCNN_CUDA
