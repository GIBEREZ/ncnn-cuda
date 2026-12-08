// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "binaryop_cuda.h"

#if NCNN_CUDA

#ifndef NCNN_BINARYOP_CUDA_DEBUG
#define NCNN_BINARYOP_CUDA_DEBUG 0
#endif

#if NCNN_BINARYOP_CUDA_DEBUG
#define BINARYOP_CUDA_DEBUG_LOG(...) NCNN_LOGE(__VA_ARGS__)
#else
#define BINARYOP_CUDA_DEBUG_LOG(...) ((void)0)
#endif

namespace ncnn {

    static bool binaryop_cuda_supported(int op_type, int scalar)
    {
        return op_type == BinaryOp::Operation_ADD || op_type == BinaryOp::Operation_MUL
               || (scalar && op_type == BinaryOp::Operation_DIV);
    }

    BinaryOp_cuda::BinaryOp_cuda()
    {
        one_blob_only = false;
        support_inplace = false;
        support_cuda = false;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int BinaryOp_cuda::load_param(const ParamDict& pd)
    {
        op_type = pd.get(0, 0);
        with_scalar = pd.get(1, 0);
        b = pd.get(2, 0.f);

#if NCNN_VALIDATION
        if (op_type < BinaryOp::Operation_ADD || op_type > BinaryOp::Operation_RREMAINDER)
            return -1;
#endif // NCNN_VALIDATION

        one_blob_only = with_scalar != 0;
        support_cuda = binaryop_cuda_supported(op_type, with_scalar);
        support_inplace = support_cuda && with_scalar != 0;

        return 0;
    }

    int BinaryOp_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const
    {
        BINARYOP_CUDA_DEBUG_LOG("  *  Running CUDA BinaryOp forward  op_type=%d with_scalar=%d b=%.4f", op_type, with_scalar, b);

        if (!binaryop_cuda_supported(op_type, with_scalar) || !with_scalar)
        {
            NCNN_LOGE("  *  CUDA BinaryOp forward error: unsupported scalar operation op_type=%d", op_type);
            return -100;
        }

        if (input_blob.empty() || input_blob.gpu_data == nullptr || (input_blob.elemsize != 4u && input_blob.elemsize != 2u))
        {
            NCNN_LOGE("  *  CUDA BinaryOp forward error: input_blob must be non-empty FP32 or 16-bit");
            return -100;
        }

        CudaMat output;
        if (output_blob.empty()
                || output_blob.dims != input_blob.dims
                || output_blob.w != input_blob.w
                || output_blob.h != input_blob.h
                || output_blob.d != input_blob.d
                || output_blob.c != input_blob.c
                || output_blob.elemsize != input_blob.elemsize
                || output_blob.allocator != opt.blob_cudaallocator
                || output_blob.gpu_data == input_blob.gpu_data)
        {
            output.create_like(input_blob, opt.blob_cudaallocator);
            if (output.empty())
            {
                NCNN_LOGE("  *  CUDA BinaryOp forward error: output allocation failed");
                return -100;
            }
        }
        else
        {
            output = output_blob;
        }

        const size_t bytes = (size_t)input_blob.total() * input_blob.elemsize;
        const cudaError_t copy_error = cudaMemcpyAsync(output.gpu_data, input_blob.gpu_data, bytes, cudaMemcpyDeviceToDevice);
        if (copy_error != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA BinaryOp forward error: input copy failed: %s", cudaGetErrorString(copy_error));
            return -1;
        }

        const int ret = binaryop_inplace_cuda(output, b, op_type, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA BinaryOp forward error: CUDA execution failed ret=%d", ret);
            return ret;
        }

        output_blob = output;
        BINARYOP_CUDA_DEBUG_LOG("  *  forward output_blob[0] w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        BINARYOP_CUDA_DEBUG_LOG("  *  CUDA BinaryOp forward done");
        return 0;
    }

    int BinaryOp_cuda::forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& opt) const
    {
        BINARYOP_CUDA_DEBUG_LOG("  *  Running CUDA BinaryOp forward  op_type=%d with_scalar=%d b=%.4f", op_type, with_scalar, b);

        if (!binaryop_cuda_supported(op_type, with_scalar) || with_scalar || bottom_blobs.size() != 2)
        {
            NCNN_LOGE("  *  CUDA BinaryOp forward error: expected two inputs for a supported non-scalar operation");
            return -100;
        }

        top_blobs.resize(1);
        const int ret = binaryop_cuda(bottom_blobs[0], bottom_blobs[1], top_blobs[0], op_type, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA BinaryOp forward error: CUDA execution failed ret=%d", ret);
            return ret;
        }

        BINARYOP_CUDA_DEBUG_LOG("  *  forward output_blob[0] w=%d,h=%d,d=%d,c=%d,dims=%d", top_blobs[0].w, top_blobs[0].h, top_blobs[0].d, top_blobs[0].c, top_blobs[0].dims);
        BINARYOP_CUDA_DEBUG_LOG("  *  CUDA BinaryOp forward done");
        return 0;
    }

    int BinaryOp_cuda::forward_inplace(CudaMat& bottom_top_blob, const Option& opt) const
    {
        BINARYOP_CUDA_DEBUG_LOG("  *  Running CUDA BinaryOp inplace  op_type=%d with_scalar=%d b=%.4f", op_type, with_scalar, b);

        if (!binaryop_cuda_supported(op_type, with_scalar) || !with_scalar)
        {
            NCNN_LOGE("  *  CUDA BinaryOp inplace error: unsupported scalar operation op_type=%d", op_type);
            return -100;
        }

        if (bottom_top_blob.empty() || bottom_top_blob.gpu_data == nullptr || (bottom_top_blob.elemsize != 4u && bottom_top_blob.elemsize != 2u))
        {
            NCNN_LOGE("  *  CUDA BinaryOp inplace error: blob must be non-empty FP32 or 16-bit");
            return -100;
        }

        const int ret = binaryop_inplace_cuda(bottom_top_blob, b, op_type, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA BinaryOp inplace error: CUDA execution failed ret=%d", ret);
            return ret;
        }

        BINARYOP_CUDA_DEBUG_LOG("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", bottom_top_blob.w, bottom_top_blob.h, bottom_top_blob.d, bottom_top_blob.c, bottom_top_blob.dims);
        BINARYOP_CUDA_DEBUG_LOG("  *  CUDA BinaryOp inplace done");
        return 0;
    }

    int BinaryOp_cuda::forward_inplace(std::vector<CudaMat>& bottom_top_blobs, const Option& opt) const
    {
        if (bottom_top_blobs.size() != 1)
        {
            NCNN_LOGE("  *  CUDA BinaryOp inplace error: expected exactly one blob");
            return -100;
        }

        return forward_inplace(bottom_top_blobs[0], opt);
    }

} // namespace ncnn

#endif // NCNN_CUDA

#undef BINARYOP_CUDA_DEBUG_LOG
