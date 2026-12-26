// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "eltwise_cuda.h"

#if NCNN_CUDA

#include <climits>

namespace ncnn {

    static bool output_matches(const CudaMat& output_blob, const CudaMat& reference)
    {
        return !output_blob.empty()
               && output_blob.dims == reference.dims
               && output_blob.w == reference.w
               && output_blob.h == reference.h
               && output_blob.d == reference.d
               && output_blob.c == reference.c
               && output_blob.elemsize == reference.elemsize
               && (reference.c == 1 || output_blob.cstep == reference.cstep)
               && output_blob.gpu_data != 0;
    }

    static bool output_aliases_input(const CudaMat& output_blob, const std::vector<CudaMat>& input_blobs)
    {
        for (size_t i = 0; i < input_blobs.size(); i++)
        {
            if (output_blob.gpu_data == input_blobs[i].gpu_data)
                return true;
        }
        return false;
    }

    static bool ensure_output(const std::vector<CudaMat>& input_blobs, CudaMat& output_blob, CudaAllocator* allocator)
    {
        if (output_matches(output_blob, input_blobs[0]) && output_blob.allocator == allocator
                && !output_aliases_input(output_blob, input_blobs))
            return true;

        CudaMat output;
        output.create_like(input_blobs[0], allocator);
        if (output.empty())
            return false;

        output_blob = output;
        return true;
    }

    Eltwise_cuda::Eltwise_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Eltwise_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Eltwise forward  op_type=%d input_count=%d coeff_count=%d", op_type, (int)input_blobs.size(), coeffs.w);

        if (input_blobs.size() < 2)
        {
            NCNN_LOGE("  *  CUDA Eltwise forward failed  at least two inputs are required");
            return -1;
        }

        if (&input_blobs == &output_blobs || output_blobs.empty())
        {
            NCNN_LOGE("  *  CUDA Eltwise forward failed  expected separate output storage");
            return -1;
        }

        if (op_type < Operation_PROD || op_type > Operation_MAX)
        {
            NCNN_LOGE("  *  CUDA Eltwise forward failed  invalid op_type=%d", op_type);
            return -1;
        }

        if (coeffs.w != 0 && (coeffs.w != (int)input_blobs.size() || !coeffs.data || coeffs.elemsize != sizeof(float) || coeffs.elempack != 1))
        {
            NCNN_LOGE("  *  CUDA Eltwise forward failed  invalid coefficients for %zu inputs", input_blobs.size());
            return -1;
        }

        const CudaMat& first = input_blobs[0];
        if (first.dims < 1 || first.dims > 4 || first.empty()
            || (first.elemsize != 4u && (first.elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage))))
        {
            NCNN_LOGE("  *  CUDA Eltwise forward failed  expected nonempty FP32, FP16 or BF16 inputs with matching storage options");
            return -1;
        }

        const size_t plane = (size_t)first.w * first.h * first.d;
        if (plane == 0 || first.c <= 0 || plane > (size_t)INT_MAX / first.c)
        {
            NCNN_LOGE("  *  CUDA Eltwise forward failed  invalid channel dimensions");
            return -1;
        }

        const bool sum2 = op_type == Operation_SUM && coeffs.w == 0 && input_blobs.size() == 2;
        const bool require_same_stride = first.elemsize == 4u && !sum2 && first.c > 1;
        for (size_t i = 0; i < input_blobs.size(); i++)
        {
            const CudaMat& input_blob = input_blobs[i];
            if (input_blob.dims != first.dims || input_blob.w != first.w || input_blob.h != first.h
                || input_blob.d != first.d || input_blob.c != first.c || input_blob.elemsize != first.elemsize
                || input_blob.cstep < plane || (require_same_stride && input_blob.cstep != first.cstep) || input_blob.empty())
            {
                NCNN_LOGE("  *  CUDA Eltwise forward failed  empty or mismatched input_blob[%zu]", i);
                return -1;
            }
        }

        CudaMat& output_blob = output_blobs[0];
        if (!ensure_output(input_blobs, output_blob, opt.blob_cudaallocator))
        {
            NCNN_LOGE("  *  CUDA Eltwise forward failed  output allocation failed");
            return -100;
        }
        if (require_same_stride && output_blob.cstep != first.cstep)
        {
            NCNN_LOGE("  *  CUDA Eltwise forward failed  output channel stride does not match inputs");
            return -1;
        }

        const int ret = eltwise_cuda(input_blobs, output_blob, op_type, coeffs, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Eltwise forward failed  eltwise_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Eltwise forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
