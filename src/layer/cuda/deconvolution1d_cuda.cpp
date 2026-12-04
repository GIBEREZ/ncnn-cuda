// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "deconvolution1d_cuda.h"

#if NCNN_CUDA

#ifndef NCNN_DECONVOLUTION1D_CUDA_DEBUG
#define NCNN_DECONVOLUTION1D_CUDA_DEBUG 0
#endif

#if NCNN_DECONVOLUTION1D_CUDA_DEBUG
#define DECONVOLUTION1D_CUDA_DEBUG_LOG(...) NCNN_LOGE(__VA_ARGS__)
#else
#define DECONVOLUTION1D_CUDA_DEBUG_LOG(...) ((void)0)
#endif

namespace ncnn {

Deconvolution1D_cuda::Deconvolution1D_cuda()
{
    support_cuda = true;
    support_packing = false;
    support_inplace = false;
    cublas_handle = 0;
}

Deconvolution1D_cuda::~Deconvolution1D_cuda()
{
    if (cublas_handle)
    {
        deconvolution1d_cuda_destroy_cublas_handle(cublas_handle);
        cublas_handle = 0;
    }
}

int Deconvolution1D_cuda::load_param(const ParamDict& pd)
{
    int ret = Deconvolution1D::load_param(pd);
    if (ret != 0)
        return ret;

    support_cuda = true;
    support_packing = false;
    support_inplace = false;
    return 0;
}

int Deconvolution1D_cuda::load_model(const ModelBin& mb)
{
    if (dynamic_weight)
        return 0;

    int ret = Deconvolution1D::load_model(mb);
    if (ret != 0)
        return ret;

    if (weight_data.elemsize != sizeof(float) || (bias_term && bias_data.elemsize != sizeof(float)))
    {
        NCNN_LOGE("  *  CUDA Deconvolution1D forward error: only FP32 weights and bias are supported");
        return -100;
    }

    const int inch = weight_data_size / num_output / kernel_w;
    Mat weight_data_transposed(weight_data_size);
    if (weight_data_transposed.empty())
    {
        NCNN_LOGE("  *  CUDA Deconvolution1D forward error: weight transform allocation failed");
        return -100;
    }

    const float* src = weight_data;
    float* dst = weight_data_transposed;
    for (int oc = 0; oc < num_output; oc++)
    {
        for (int q = 0; q < inch; q++)
        {
            for (int k = 0; k < kernel_w; k++)
            {
                dst[((size_t)oc * kernel_w + k) * inch + q] = src[((size_t)oc * inch + q) * kernel_w + k];
            }
        }
    }

    weight_blob = CudaMat(weight_data_transposed);
    if (weight_blob.empty())
    {
        NCNN_LOGE("  *  CUDA Deconvolution1D forward error: weight upload failed");
        return -100;
    }

    if (bias_term)
    {
        bias_blob = CudaMat(bias_data);
        if (bias_blob.empty())
        {
            NCNN_LOGE("  *  CUDA Deconvolution1D forward error: bias upload failed");
            return -100;
        }
    }

    cublas_handle = deconvolution1d_cuda_create_cublas_handle();
    if (!cublas_handle)
    {
        NCNN_LOGE("  *  CUDA Deconvolution1D forward error: cannot create cuBLAS handle");
        return -1;
    }

    return 0;
}

int Deconvolution1D_cuda::forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& /*opt*/) const
{
    DECONVOLUTION1D_CUDA_DEBUG_LOG(
        "  *  Running CUDA Deconvolution1D forward  num_output=%d kernel_w=%d dilation_w=%d stride_w=%d pad_left=%d pad_right=%d output_pad_right=%d output_w=%d bias=%d activation=%d",
        num_output, kernel_w, dilation_w, stride_w, pad_left, pad_right, output_pad_right, output_w, bias_term, activation_type);

    if (dynamic_weight)
    {
        NCNN_LOGE("  *  CUDA Deconvolution1D forward error: single-input forward requires static weights");
        return -100;
    }

    if (bottom_blob.empty() || bottom_blob.gpu_data == 0 || bottom_blob.elemsize != sizeof(float))
    {
        NCNN_LOGE("  *  CUDA Deconvolution1D forward error: input must be non-empty FP32");
        return -100;
    }

    if (bottom_blob.dims != 1 && bottom_blob.dims != 2)
    {
        NCNN_LOGE("  *  CUDA Deconvolution1D forward error: unsupported input dims=%d", bottom_blob.dims);
        return -100;
    }

    const int inch = bottom_blob.dims == 2 ? bottom_blob.h : 1;
    if (inch <= 0 || (size_t)weight_data_size != (size_t)inch * num_output * kernel_w)
    {
        NCNN_LOGE("  *  CUDA Deconvolution1D forward error: weight size does not match input channels");
        return -100;
    }

    if (weight_blob.empty() || (bias_term && bias_blob.empty()) || !cublas_handle)
    {
        NCNN_LOGE("  *  CUDA Deconvolution1D forward error: model buffers are not ready");
        return -100;
    }

    float activation_param0 = activation_params.w >= 1 ? activation_params[0] : 0.f;
    float activation_param1 = activation_params.w >= 2 ? activation_params[1] : 0.f;
    int ret = deconvolution1d_cuda_forward(
                  bottom_blob,
                  weight_blob,
                  bias_blob,
                  inch,
                  num_output,
                  kernel_w,
                  dilation_w,
                  stride_w,
                  pad_left,
                  pad_right,
                  output_pad_right,
                  output_w,
                  activation_type,
                  activation_param0,
                  activation_param1,
                  false,
                  cublas_handle,
                  col_blob,
                  top_blob);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA Deconvolution1D forward error: execution failed ret=%d", ret);
        return ret;
    }

    DECONVOLUTION1D_CUDA_DEBUG_LOG("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", top_blob.w, top_blob.h, top_blob.d, top_blob.c, top_blob.dims);
    DECONVOLUTION1D_CUDA_DEBUG_LOG("  *  CUDA Deconvolution1D forward done");
    return 0;
}

int Deconvolution1D_cuda::forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& /*opt*/) const
{
    DECONVOLUTION1D_CUDA_DEBUG_LOG(
        "  *  Running CUDA Deconvolution1D forward  dynamic_weight=%d dilation_w=%d stride_w=%d pad_left=%d pad_right=%d output_pad_right=%d output_w=%d bias=%d activation=%d",
        dynamic_weight, dilation_w, stride_w, pad_left, pad_right, output_pad_right, output_w, bias_term, activation_type);

    if (!dynamic_weight)
    {
        if (bottom_blobs.size() != 1)
        {
            NCNN_LOGE("  *  CUDA Deconvolution1D forward error: expected one input for static weights");
            return -100;
        }

        top_blobs.resize(1);
        return forward(bottom_blobs[0], top_blobs[0], Option());
    }

    if (bottom_blobs.size() < 2 || (bias_term && bottom_blobs.size() < 3))
    {
        NCNN_LOGE("  *  CUDA Deconvolution1D forward error: dynamic weights require input, weight and configured bias");
        return -100;
    }

    const CudaMat& bottom_blob = bottom_blobs[0];
    const CudaMat& dynamic_weight_blob = bottom_blobs[1];
    CudaMat empty_bias;
    const CudaMat& dynamic_bias_blob = bias_term ? bottom_blobs[2] : empty_bias;

    if (bottom_blob.empty() || bottom_blob.gpu_data == 0 || bottom_blob.elemsize != sizeof(float))
    {
        NCNN_LOGE("  *  CUDA Deconvolution1D forward error: dynamic input must be non-empty FP32");
        return -100;
    }

    if ((bottom_blob.dims != 1 && bottom_blob.dims != 2) || dynamic_weight_blob.dims != 3 ||
            dynamic_weight_blob.elemsize != sizeof(float) || dynamic_weight_blob.empty() ||
            dynamic_weight_blob.w <= 0 || dynamic_weight_blob.h <= 0 || dynamic_weight_blob.c <= 0)
    {
        NCNN_LOGE("  *  CUDA Deconvolution1D forward error: invalid dynamic input or weight tensor");
        return -100;
    }

    const int inch = bottom_blob.dims == 2 ? bottom_blob.h : 1;
    if (inch != dynamic_weight_blob.c || (bias_term && (dynamic_bias_blob.empty() || dynamic_bias_blob.elemsize != sizeof(float))))
    {
        NCNN_LOGE("  *  CUDA Deconvolution1D forward error: dynamic tensor shape mismatch");
        return -100;
    }

    float activation_param0 = activation_params.w >= 1 ? activation_params[0] : 0.f;
    float activation_param1 = activation_params.w >= 2 ? activation_params[1] : 0.f;

    top_blobs.resize(1);
    int ret = deconvolution1d_cuda_forward(
                  bottom_blob,
                  dynamic_weight_blob,
                  dynamic_bias_blob,
                  inch,
                  dynamic_weight_blob.h,
                  dynamic_weight_blob.w,
                  dilation_w,
                  stride_w,
                  pad_left,
                  pad_right,
                  output_pad_right,
                  output_w,
                  activation_type,
                  activation_param0,
                  activation_param1,
                  true,
                  cublas_handle,
                  col_blob,
                  top_blobs[0]);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA Deconvolution1D forward error: dynamic execution failed ret=%d", ret);
        return ret;
    }

    DECONVOLUTION1D_CUDA_DEBUG_LOG("  *  forward output_blob[0] w=%d,h=%d,d=%d,c=%d,dims=%d", top_blobs[0].w, top_blobs[0].h, top_blobs[0].d, top_blobs[0].c, top_blobs[0].dims);
    DECONVOLUTION1D_CUDA_DEBUG_LOG("  *  CUDA Deconvolution1D forward done");
    return 0;
}

} // namespace ncnn

#undef DECONVOLUTION1D_CUDA_DEBUG_LOG
#endif // NCNN_CUDA
