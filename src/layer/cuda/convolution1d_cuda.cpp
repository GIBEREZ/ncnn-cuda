// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "convolution1d_cuda.h"

#if NCNN_CUDA

namespace ncnn {

Convolution1D_cuda::Convolution1D_cuda()
{
    support_cuda = true;
    cublas_handle = 0;
}

int Convolution1D_cuda::load_param(const ParamDict& pd)
{
    int ret = Convolution1D::load_param(pd);
    if (ret != 0)
        return ret;

    support_cuda = true;
    return 0;
}

int Convolution1D_cuda::load_model(const ModelBin& mb)
{
    if (dynamic_weight)
        return 0;

    int ret = Convolution1D::load_model(mb);
    if (ret != 0)
        return ret;

    if (weight_data.elemsize != sizeof(float))
        return -100;

    weight_blob = CudaMat(weight_data);
    if (weight_blob.empty())
        return -100;

    if (bias_term)
    {
        if (bias_data.elemsize != sizeof(float))
            return -100;

        bias_blob = CudaMat(bias_data);
        if (bias_blob.empty())
            return -100;
    }

    return 0;
}

int Convolution1D_cuda::forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& /*opt*/) const
{
    if (dynamic_weight || !support_cuda)
        return -1;

    return forward_cuda(bottom_blob, weight_blob, bias_blob, num_output, kernel_w, top_blob);
}

int Convolution1D_cuda::forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& opt) const
{
    if (!dynamic_weight)
    {
        if (bottom_blobs.empty())
            return -100;

        top_blobs.resize(1);
        return forward(bottom_blobs[0], top_blobs[0], opt);
    }

    if (bottom_blobs.size() < 2 || (bias_term && bottom_blobs.size() < 3))
        return -100;

    const CudaMat& bottom_blob = bottom_blobs[0];
    const CudaMat& dynamic_weight_blob = bottom_blobs[1];
    CudaMat empty_bias;
    const CudaMat& dynamic_bias_blob = bias_term ? bottom_blobs[2] : empty_bias;

    if (dynamic_weight_blob.dims != 3 || dynamic_weight_blob.w <= 0 || dynamic_weight_blob.h <= 0 || dynamic_weight_blob.c <= 0)
        return -100;
    if (dynamic_weight_blob.elemsize != sizeof(float) || (bias_term && dynamic_bias_blob.elemsize != sizeof(float)))
        return -100;

    top_blobs.resize(1);
    return forward_cuda(bottom_blob, dynamic_weight_blob, dynamic_bias_blob, dynamic_weight_blob.c, dynamic_weight_blob.w, top_blobs[0]);
}

} // namespace ncnn

#endif // NCNN_CUDA
