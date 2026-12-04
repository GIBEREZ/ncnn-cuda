// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "swiglu_cuda.h"

#if NCNN_CUDA

#include <stdlib.h>

namespace ncnn {

static bool swiglu_cuda_debug_enabled()
{
    static const bool enabled = getenv("NCNN_CUDA_DEBUG") != 0;
    return enabled;
}

SwiGLU_cuda::SwiGLU_cuda()
{
    one_blob_only = false;
    support_inplace = false;
    support_cuda = true;
}

int SwiGLU_cuda::forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& /*opt*/) const
{
    const bool debug = swiglu_cuda_debug_enabled();
    if (debug)
        NCNN_LOGE("  *  Running CUDA SwiGLU forward  sigmoid_scale=%.4f up_offset=%.4f activation_limit=%.4f", sigmoid_scale, up_offset, activation_limit);

    if (bottom_blobs.size() != 2)
    {
        NCNN_LOGE("  *  CUDA SwiGLU forward failed: expected 2 inputs, got %zu", bottom_blobs.size());
        return -1;
    }

    const CudaMat& gate = bottom_blobs[0];
    const CudaMat& up = bottom_blobs[1];
    if (gate.empty() || up.empty() || !gate.gpu_data || !up.gpu_data
            || gate.dims < 1 || gate.dims > 4
            || gate.elemsize != sizeof(float) || up.elemsize != sizeof(float))
    {
        NCNN_LOGE("  *  CUDA SwiGLU forward failed: inputs must be non-empty FP32 tensors");
        return -1;
    }

    if (gate.dims != up.dims || gate.w != up.w || gate.h != up.h || gate.d != up.d || gate.c != up.c)
    {
        NCNN_LOGE("  *  CUDA SwiGLU forward failed: gate and up shapes must match");
        return -1;
    }

    if (top_blobs.empty())
        top_blobs.resize(1);

    CudaMat& top_blob = top_blobs[0];
    const bool output_matches = !top_blob.empty() && top_blob.gpu_data
                                && top_blob.dims == gate.dims
                                && top_blob.w == gate.w
                                && top_blob.h == gate.h
                                && top_blob.d == gate.d
                                && top_blob.c == gate.c
                                && top_blob.elemsize == gate.elemsize;
    if (!output_matches)
    {
        top_blob.release();
        top_blob.create_like(gate);
    }
    if (top_blob.empty() || !top_blob.gpu_data)
    {
        NCNN_LOGE("  *  CUDA SwiGLU forward failed: cannot allocate output tensor");
        return -100;
    }

    const int ret = swiglu_cuda(gate, up, top_blob, sigmoid_scale, up_offset, activation_limit);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA SwiGLU forward failed: kernel launch error %d", ret);
        return ret;
    }

    if (debug)
    {
        NCNN_LOGE("  *  forward output_blob[0] w=%d,h=%d,d=%d,c=%d,dims=%d", top_blob.w, top_blob.h, top_blob.d, top_blob.c, top_blob.dims);
        NCNN_LOGE("  *  CUDA SwiGLU forward done");
    }

    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
