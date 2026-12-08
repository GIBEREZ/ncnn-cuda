// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "convolution3d_cuda.h"

#if NCNN_CUDA

#include <cstdlib>

namespace ncnn {

    static bool convolution3d_cuda_debug_enabled()
    {
        static const bool enabled = std::getenv("NCNN_CONV3D_CUDA_DEBUG") != 0;
        return enabled;
    }

    Convolution3D_cuda::Convolution3D_cuda()
    {
        one_blob_only = true;
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        cublas_handle = 0;
    }

    Convolution3D_cuda::~Convolution3D_cuda()
    {
        if (cublas_handle)
        {
            convolution3d_cuda_destroy_cublas_handle(cublas_handle);
            cublas_handle = 0;
        }
    }

    int Convolution3D_cuda::load_param(const ParamDict& pd)
    {
        int ret = Convolution3D::load_param(pd);
        if (ret != 0)
            return ret;

        support_cuda = true;
        support_inplace = false;
        return 0;
    }

    int Convolution3D_cuda::load_model(const ModelBin& mb)
    {
        int ret = Convolution3D::load_model(mb);
        if (ret != 0)
            return ret;

        if (weight_data.elemsize != sizeof(float) || (bias_term && bias_data.elemsize != sizeof(float)))
        {
            NCNN_LOGE("  *  CUDA Convolution3D forward failed: only FP32 weights are supported");
            return -100;
        }

        weight_fp16.release();
        weight_bf16.release();
        Mat weights = weight_data.dims == 1 ? weight_data : weight_data.reshape(weight_data_size);
        if (weights.empty() || weights.w != weight_data_size)
            return -100;
        weights.cstep = weights.w;
        weight_blob = CudaMat(weights);
        if (!weight_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Convolution3D forward failed: weight upload returned empty");
            return -100;
        }

        if (bias_term)
        {
            Mat bias = bias_data.dims == 1 ? bias_data : bias_data.reshape(num_output);
            if (bias.empty() || bias.w != num_output)
                return -100;
            bias.cstep = bias.w;
            bias_blob = CudaMat(bias);
            if (!bias_blob.gpu_data)
            {
                NCNN_LOGE("  *  CUDA Convolution3D forward failed: bias upload returned empty");
                return -100;
            }
        }

        if (!bias_term)
            bias_blob.release();
        weight_winograd_blob.release();
        if (!cublas_handle)
            cublas_handle = convolution3d_cuda_create_cublas_handle();
        if (!cublas_handle)
        {
            NCNN_LOGE("  *  CUDA Convolution3D forward failed: cannot create cuBLAS handle");
            return -1;
        }

        return 0;
    }

    int Convolution3D_cuda::upload_model(const Option& opt)
    {
        (void)opt;
        return 0;
    }

    int Convolution3D_cuda::forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& opt) const
    {
        const bool debug = convolution3d_cuda_debug_enabled();
        if (debug)
        {
            NCNN_LOGE(
                "  *  Running CUDA Convolution3D forward  kernel=%dx%dx%d stride=%dx%dx%d dilation=%dx%dx%d pad=%d,%d,%d,%d,%d,%d bias=%d activation=%d",
                kernel_w, kernel_h, kernel_d,
                stride_w, stride_h, stride_d,
                dilation_w, dilation_h, dilation_d,
                pad_left, pad_right, pad_top, pad_bottom, pad_front, pad_behind,
                bias_term, activation_type);
        }

        // Keep each scratch-buffer producer and consumer together on the legacy stream.
        std::lock_guard<std::mutex> lock(submission_mutex);
        const int ret = bottom_blob.elemsize == 2u ? forward16(bottom_blob, top_blob, opt) : convolution3d_cuda_forward(
                              bottom_blob,
                              weight_blob,
                              bias_blob,
                              cublas_handle,
                              num_output,
                              kernel_w,
                              kernel_h,
                              kernel_d,
                              dilation_w,
                              dilation_h,
                              dilation_d,
                              stride_w,
                              stride_h,
                              stride_d,
                              pad_left,
                              pad_right,
                              pad_top,
                              pad_bottom,
                              pad_front,
                              pad_behind,
                              pad_value,
                              bias_term,
                              activation_type,
                              activation_params,
                              top_blob,
                              workspace_blob,
                              weight_winograd_blob);

        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Convolution3D forward failed ret=%d", ret);
            return ret;
        }

        if (debug)
        {
            NCNN_LOGE(
                "  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d",
                top_blob.w, top_blob.h, top_blob.d, top_blob.c, top_blob.dims);
            NCNN_LOGE("  *  CUDA Convolution3D forward done");
        }

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
