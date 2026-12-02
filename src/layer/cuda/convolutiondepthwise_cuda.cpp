// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "convolutiondepthwise_cuda.h"

namespace ncnn {

ConvolutionDepthWise_cuda::ConvolutionDepthWise_cuda()
{
    support_cuda = true;
}

int ConvolutionDepthWise_cuda::load_param(const ParamDict& pd)
{
    int ret = ConvolutionDepthWise::load_param(pd);
    if (ret != 0)
        return ret;

    support_cuda = int8_scale_term == 0;
    return 0;
}

int ConvolutionDepthWise_cuda::load_model(const ModelBin& mb)
{
    int ret = ConvolutionDepthWise::load_model(mb);
    if (ret != 0 || dynamic_weight)
        return ret;

    if (weight_data.elemsize != sizeof(float))
        return -1;

    weight_blob = CudaMat(weight_data);
    if (weight_blob.empty())
        return -100;

    if (bias_term)
    {
        if (bias_data.elemsize != sizeof(float))
            return -1;

        bias_blob = CudaMat(bias_data);
        if (bias_blob.empty())
            return -100;
    }

    return 0;
}

int ConvolutionDepthWise_cuda::upload_model(const Option& /*opt*/)
{
    return 0;
}

int ConvolutionDepthWise_cuda::forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& opt) const
{
    if (dynamic_weight)
        return -1;
    if (!support_cuda)
        return -1;

    if (bottom_blob.empty() || bottom_blob.elemsize != sizeof(float))
        return -100;
    if (bottom_blob.c % group != 0 || num_output % group != 0)
        return -100;
    if ((size_t)weight_data_size != (size_t)bottom_blob.c * num_output / group * kernel_w * kernel_h)
        return -100;

    return forward_cuda(bottom_blob, weight_blob, bias_blob, num_output, kernel_w, kernel_h, top_blob);
}

int ConvolutionDepthWise_cuda::forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& opt) const
{
    if (!dynamic_weight)
    {
        if (bottom_blobs.empty())
            return -100;

        top_blobs.resize(1);
        return forward(bottom_blobs[0], top_blobs[0], opt);
    }

    return forward_dynamic(bottom_blobs, top_blobs);
}

} // namespace ncnn
