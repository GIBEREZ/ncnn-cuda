// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "convolutiondepthwise_cuda.h"

#if NCNN_CUDA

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
        if (dynamic_weight || !support_cuda)
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  invalid static FP32 dispatch");
            return -1;
        }

        return convolutiondepthwise_cuda(*this, bottom_blob, weight_blob, bias_blob, top_blob, opt);
    }

    int ConvolutionDepthWise_cuda::forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& opt) const
    {
        if (bottom_blobs.empty())
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  missing input");
            return -100;
        }

        if (!dynamic_weight)
        {
            top_blobs.resize(1);
            return forward(bottom_blobs[0], top_blobs[0], opt);
        }

        if (bottom_blobs.size() < (bias_term ? 3u : 2u))
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  missing dynamic weights or bias");
            return -100;
        }

        const CudaMat empty_bias;
        top_blobs.resize(1);
        return convolutiondepthwise_cuda(*this, bottom_blobs[0], bottom_blobs[1],
                                         bias_term ? bottom_blobs[2] : empty_bias, top_blobs[0], opt);
    }

} // namespace ncnn

#endif // NCNN_CUDA
