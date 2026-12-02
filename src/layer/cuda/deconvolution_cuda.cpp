// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "deconvolution_cuda.h"

namespace ncnn {

Deconvolution_cuda::Deconvolution_cuda()
{
    support_cuda = true;
    support_packing = false;
    cublas_handle = 0;
}

Deconvolution_cuda::~Deconvolution_cuda()
{
    if (cublas_handle)
    {
        deconvolution_cuda_destroy_cublas_handle(cublas_handle);
        cublas_handle = 0;
    }
}

int Deconvolution_cuda::load_param(const ParamDict& pd)
{
    int ret = Deconvolution::load_param(pd);
    if (ret != 0)
        return ret;

    support_cuda = true;
    support_packing = false;
    return 0;
}

int Deconvolution_cuda::load_model(const ModelBin& mb)
{
    if (dynamic_weight)
        return 0;

    int ret = Deconvolution::load_model(mb);
    if (ret != 0)
        return ret;

    if (weight_data.elemsize != sizeof(float) ||
            (bias_term && bias_data.elemsize != sizeof(float)))
        return -1;

    const int maxk = kernel_w * kernel_h;
    const int inch = weight_data_size / num_output / maxk;

    // cuBLAS consumes the column-major view of [maxk * num_output, inch].
    Mat weight_data_transposed(maxk * num_output * inch);
    if (weight_data_transposed.empty())
        return -100;

    const float* src = weight_data;
    float* dst = weight_data_transposed;
    for (int oc = 0; oc < num_output; oc++)
    {
        for (int k = 0; k < maxk; k++)
        {
            float* dstptr = dst + ((size_t)oc * maxk + k) * inch;
            const float* srcptr = src + (size_t)oc * inch * maxk + k;
            for (int q = 0; q < inch; q++)
            {
                dstptr[q] = srcptr[(size_t)q * maxk];
            }
        }
    }

    weight_blob = CudaMat(weight_data_transposed);
    if (weight_blob.empty())
        return -100;

    if (bias_term)
    {
        bias_blob = CudaMat(bias_data);
        if (bias_blob.empty())
            return -100;
    }

    cublas_handle = deconvolution_cuda_create_cublas_handle();
    if (!cublas_handle)
        return -1;

    return 0;
}

int Deconvolution_cuda::upload_model(const Option& opt)
{
    (void)opt;
    return 0;
}

int Deconvolution_cuda::forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& opt) const
{
    (void)opt;

    if (dynamic_weight)
        return -1;
    if (bottom_blob.empty() || bottom_blob.elemsize != sizeof(float))
        return -100;
    if (weight_blob.empty() || (bias_term && bias_blob.empty()) || !cublas_handle)
        return -100;

    const int inch = bottom_blob.dims == 3 ? bottom_blob.c : 1;
    if (bottom_blob.dims != 2 && bottom_blob.dims != 3)
        return -100;
    if ((size_t)weight_data_size != (size_t)inch * num_output * kernel_w * kernel_h)
        return -100;

    return forward_cuda(bottom_blob, weight_blob, bias_blob, inch, top_blob);
}

int Deconvolution_cuda::forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& opt) const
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
