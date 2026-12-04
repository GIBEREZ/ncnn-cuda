// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "unaryop_cuda.h"

#if NCNN_CUDA

#include <stdlib.h>

namespace ncnn {

static bool unaryop_cuda_debug_enabled()
{
    static const bool enabled = getenv("NCNN_CUDA_DEBUG") != 0;
    return enabled;
}

static bool unaryop_cuda_output_matches(const CudaMat& output_blob, const CudaMat& input_blob)
{
    return !output_blob.empty() && output_blob.gpu_data
           && output_blob.dims == input_blob.dims
           && output_blob.w == input_blob.w
           && output_blob.h == input_blob.h
           && output_blob.d == input_blob.d
           && output_blob.c == input_blob.c
           && output_blob.elemsize == input_blob.elemsize;
}

UnaryOp_cuda::UnaryOp_cuda()
    : UnaryOp()
{
    support_cuda = true;
}

int UnaryOp_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& /*opt*/) const
{
    const bool debug = unaryop_cuda_debug_enabled();
    if (debug)
        NCNN_LOGE("  *  Running CUDA UnaryOp forward  op_type=%d", op_type);

    if (input_blob.empty() || !input_blob.gpu_data || input_blob.dims < 1 || input_blob.dims > 4
        || input_blob.elemsize != sizeof(float))
    {
        NCNN_LOGE("  *  CUDA UnaryOp forward failed: invalid FP32 input tensor");
        return -1;
    }

    if (!unaryop_cuda_output_matches(output_blob, input_blob))
    {
        output_blob.create_like(input_blob);
    }
    if (output_blob.empty() || !output_blob.gpu_data)
    {
        NCNN_LOGE("  *  CUDA UnaryOp forward failed: cannot allocate output tensor");
        return -100;
    }

    const int ret = unaryop_cuda(input_blob, output_blob, op_type);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA UnaryOp forward failed: kernel launch error %d", ret);
        return ret;
    }

    if (debug)
    {
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA UnaryOp forward done");
    }

    return 0;
}

int UnaryOp_cuda::forward_inplace(CudaMat& bottom_top_blob, const Option& /*opt*/) const
{
    const bool debug = unaryop_cuda_debug_enabled();
    if (debug)
        NCNN_LOGE("  *  Running CUDA UnaryOp inplace  op_type=%d", op_type);

    if (bottom_top_blob.empty() || !bottom_top_blob.gpu_data || bottom_top_blob.dims < 1 || bottom_top_blob.dims > 4
        || bottom_top_blob.elemsize != sizeof(float))
    {
        NCNN_LOGE("  *  CUDA UnaryOp inplace failed: invalid FP32 tensor");
        return -1;
    }

    const int ret = unaryop_cuda_inplace(bottom_top_blob, op_type);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA UnaryOp inplace failed: kernel launch error %d", ret);
        return ret;
    }

    if (debug)
    {
        NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", bottom_top_blob.w, bottom_top_blob.h, bottom_top_blob.d, bottom_top_blob.c, bottom_top_blob.dims);
        NCNN_LOGE("  *  CUDA UnaryOp inplace done");
    }

    return 0;
}

int UnaryOp_cuda::forward_inplace(std::vector<CudaMat>& bottom_top_blobs, const Option& opt) const
{
    if (bottom_top_blobs.size() != 1)
    {
        NCNN_LOGE("  *  CUDA UnaryOp inplace failed: expected 1 input, got %zu", bottom_top_blobs.size());
        return -100;
    }

    return forward_inplace(bottom_top_blobs[0], opt);
}

} // namespace ncnn

#endif // NCNN_CUDA
