// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "interp_cuda.h"

#if NCNN_CUDA

namespace ncnn {

static Mat cuda_blob_shape(const CudaMat& blob);

Interp_cuda::Interp_cuda()
{
    support_cuda = true;
}

int Interp_cuda::load_param(const ParamDict& pd)
{
    int ret = Interp::load_param(pd);
    if (ret != 0)
        return ret;

    support_cuda = true;
    return 0;
}

int Interp_cuda::forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& /*opt*/) const
{
    int w = bottom_blob.w;
    int h = bottom_blob.h;

    int outw = output_width;
    int outh = output_height;
    if (bottom_blob.dims == 1)
    {
        w = 1;
        h = 1;
    }
    if (outw == 0 || outh == 0)
    {
        outw = static_cast<int>(w * width_scale);
        outh = static_cast<int>(h * height_scale);
    }
    if (!size_expr.empty())
    {
        std::vector<Mat> bottom_blob_shapes(1);
        bottom_blob_shapes[0] = cuda_blob_shape(bottom_blob);
        if (eval_size_expr(bottom_blob_shapes, outw, outh) != 0)
            return -1;
    }

    return forward_cuda(bottom_blob, top_blob, outw, outh);
}

static Mat cuda_blob_shape(const CudaMat& blob)
{
    if (blob.dims == 1)
        return Mat(blob.w, (void*)0, blob.elemsize);
    if (blob.dims == 2)
        return Mat(blob.w, blob.h, (void*)0, blob.elemsize);
    if (blob.dims == 3)
        return Mat(blob.w, blob.h, blob.c, (void*)0, blob.elemsize);
    if (blob.dims == 4)
        return Mat(blob.w, blob.h, blob.d, blob.c, (void*)0, blob.elemsize);
    return Mat();
}

int Interp_cuda::forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& /*opt*/) const
{
    if (bottom_blobs.empty())
        return -100;

    const CudaMat& bottom_blob = bottom_blobs[0];

    int outw = output_width;
    int outh = output_height;
    if (bottom_blobs.size() > 1)
    {
        outw = bottom_blobs[1].w;
        outh = bottom_blobs[1].h;
    }

    if (!size_expr.empty())
    {
        std::vector<Mat> bottom_blob_shapes(bottom_blobs.size());
        for (size_t i = 0; i < bottom_blobs.size(); i++)
            bottom_blob_shapes[i] = cuda_blob_shape(bottom_blobs[i]);

        if (eval_size_expr(bottom_blob_shapes, outw, outh) != 0)
            return -1;
    }

    int w = bottom_blob.w;
    int h = bottom_blob.h;
    if (bottom_blob.dims == 1)
    {
        w = 1;
        h = 1;
    }
    if (outw == 0 || outh == 0)
    {
        outw = static_cast<int>(w * width_scale);
        outh = static_cast<int>(h * height_scale);
    }

    top_blobs.resize(1);
    return forward_cuda(bottom_blob, top_blobs[0], outw, outh);
}

} // namespace ncnn

#endif // NCNN_CUDA
