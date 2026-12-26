// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "reduction_cuda.h"

#if NCNN_CUDA
namespace ncnn {

    static bool reduction_cuda_reuse_output(const CudaMat& output_blob, int dims, int w, int h, int d, int c, size_t elemsize)
    {
        return output_blob.dims == dims && output_blob.w == w && output_blob.h == h
               && output_blob.d == d && output_blob.c == c && output_blob.elemsize == elemsize;
    }

    static int reduction_cuda_prepare_output(CudaMat& output_blob, int dims, int w, int h, int d, int c, size_t elemsize, CudaAllocator* allocator)
    {
        if (!output_blob.empty() && output_blob.allocator == allocator && reduction_cuda_reuse_output(output_blob, dims, w, h, d, c, elemsize))
            return 0;

        output_blob.release();

        if (dims == 1)
            output_blob.create(w, elemsize, allocator);
        else if (dims == 2)
            output_blob.create(w, h, elemsize, allocator);
        else if (dims == 3)
            output_blob.create(w, h, c, elemsize, allocator);
        else if (dims == 4)
            output_blob.create(w, h, d, c, elemsize, allocator);
        else
            return -1;

        return output_blob.empty() ? -100 : 0;
    }

    Reduction_cuda::Reduction_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Reduction_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Reduction forward  operation=%d reduce_all=%d keepdims=%d coeff=%g", operation, reduce_all, keepdims, coeff);
        if (input_blob.empty() || input_blob.dims < 1 || input_blob.dims > 4
            || (input_blob.elemsize != 4u && !(input_blob.elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage))))
        {
            NCNN_LOGE("  *  CUDA Reduction forward failed  invalid input shape or storage");
            return -1;
        }
        if (operation < ReductionOp_SUM || operation > ReductionOp_LogSumExp)
        {
            NCNN_LOGE("  *  CUDA Reduction forward failed  invalid operation=%d", operation);
            return -1;
        }
        const int* axis = axes;
        for (int i = 0; !reduce_all && i < axes.w; i++)
        {
            if (axis[i] < -input_blob.dims || axis[i] >= input_blob.dims)
            {
                NCNN_LOGE("  *  CUDA Reduction forward failed  invalid axis=%d for dims=%d", axis[i], input_blob.dims);
                return -1;
            }
        }

        bool reduce_w, reduce_h, reduce_d, reduce_c;
        int outdims, outw, outh, outd, outc;
        resolve_reduce_flags_and_output_shape(input_blob.shape(), reduce_w, reduce_h, reduce_d, reduce_c,
                                              outdims, outw, outh, outd, outc);
        const int output_dims = outdims == 0 ? 1 : outdims;
        const int alloc_ret = reduction_cuda_prepare_output(output_blob, output_dims, outw, outh, outd, outc, input_blob.elemsize, opt.blob_cudaallocator);
        if (alloc_ret != 0)
        {
            NCNN_LOGE("  *  CUDA Reduction forward failed  output allocation failed  %d", alloc_ret);
            return alloc_ret;
        }

        const int ret = reduction_cuda(*this, input_blob, output_blob, reduce_w, reduce_h, reduce_d, reduce_c, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Reduction forward failed  reduction_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Reduction forward done");
        return 0;
    }

} // namespace ncnn
#endif // NCNN_CUDA
