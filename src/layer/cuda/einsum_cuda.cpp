// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "einsum_cuda.h"

#if NCNN_CUDA
#include <limits.h>

namespace ncnn {

    Einsum_cuda::Einsum_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    // Collapse repeated labels by adding their strides. The output labels
    // occupy the first axes, as required by the NCNN equation parser.
    static bool describe_operand(const CudaMat& blob, const std::string& token, EinsumCudaOperand& op, EinsumCudaShape& shape)
    {
        if (blob.dims < 1 || blob.dims > 4 || token.size() != (size_t)blob.dims)
            return false;

        op.data = blob.gpu_data;
        for (int axis = 0; axis < blob.dims; ++axis)
        {
            const int label = token[axis] - 'i';
            if (label < 0 || label >= 16)
                return false;

            const bool channel = axis == 0 && blob.dims >= 3;
            const int reverse = blob.dims - 1 - axis;
            const int length = channel ? blob.c : reverse == 2 ? blob.d : reverse == 1 ? blob.h : blob.w;
            if (shape.extent[label] != 0 && shape.extent[label] != length)
                return false;
            shape.extent[label] = length;
            if (label >= shape.dimensions)
                shape.dimensions = label + 1;
            if (length > 1)
                op.stride[label] += channel ? (int)blob.cstep : reverse == 2 ? blob.h * blob.w : reverse == 1 ? blob.w : 1;
        }
        return true;
    }

    int Einsum_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
                             CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Einsum forward  inputs=%zu output=%s", input_blobs.size(), rhs_token.c_str());
        const bool trace = lhs_tokens.empty() && rhs_token == "ii";
        if (input_blobs.empty() || input_blobs.size() > INT_MAX || input_blobs.size() != (trace ? 1u : lhs_tokens.size())
            || output_blobs.size() != 1 || &input_blobs == &output_blobs || rhs_token.empty() || rhs_token.size() > 4)
        {
            NCNN_LOGE("  *  CUDA Einsum forward failed  equation and tensor counts disagree");
            return -1;
        }

        const size_t bytes = input_blobs[0].elemsize;
        if (bytes != 4u && (bytes != 2u || (!opt.use_fp16_storage && !opt.use_bf16_storage)))
        {
            NCNN_LOGE("  *  CUDA Einsum forward failed  expected FP32 or enabled FP16/BF16 storage");
            return -1;
        }

        EinsumCudaShape shape = {};
        shape.outputs = trace ? 0 : (int)rhs_token.size();
        std::vector<EinsumCudaOperand> operands(input_blobs.size());
        for (size_t b = 0; b < input_blobs.size(); ++b)
        {
            const CudaMat& blob = input_blobs[b];
            if (blob.empty() || !blob.gpu_data || blob.elemsize != bytes
                || !describe_operand(blob, trace ? rhs_token : lhs_tokens[b], operands[b], shape))
            {
                NCNN_LOGE("  *  CUDA Einsum forward failed  input_blob[%zu] is empty or incompatible with the equation or storage", b);
                return -1;
            }
        }
        for (int d = 0; d < shape.outputs; ++d)
        {
            if (rhs_token[d] != 'i' + d || !shape.extent[d])
            {
                NCNN_LOGE("  *  CUDA Einsum forward failed  output labels must be present and in canonical order");
                return -1;
            }
        }
        for (int d = shape.outputs; d < shape.dimensions; ++d)
            if (!shape.extent[d])
                shape.extent[d] = 1;

        CudaMat& output_blob = output_blobs[0];
        const int* size = shape.extent;
        if (shape.outputs <= 1)
            output_blob.create(trace ? 1 : size[0], bytes, opt.blob_cudaallocator);
        else if (shape.outputs == 2)
            output_blob.create(size[1], size[0], bytes, opt.blob_cudaallocator);
        else if (shape.outputs == 3)
            output_blob.create(size[2], size[1], size[0], bytes, opt.blob_cudaallocator);
        else
            output_blob.create(size[3], size[2], size[1], size[0], bytes, opt.blob_cudaallocator);
        if (output_blob.empty() || !output_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Einsum forward failed  output allocation failed");
            return -100;
        }

        const int ret = einsum_cuda(operands, shape, output_blob, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Einsum forward failed  einsum_cuda returned %d", ret);
            return ret;
        }
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Einsum forward done");
        return 0;
    }

} // namespace ncnn
#endif // NCNN_CUDA
