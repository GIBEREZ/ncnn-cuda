// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "convolution3d_cuda.h"

#if NCNN_CUDA

#include <string.h>

namespace ncnn {

    Convolution3D_cuda::Convolution3D_cuda()
    {
        one_blob_only = true;
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        weight_storage = Unprepared;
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
        weight_blob.release();
        weight_winograd_blob.release();
        bias_blob.release();
        weight_storage = Unprepared;

        const int ret = Convolution3D::load_model(mb);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Convolution3D forward failed  load_model returned %d", ret);
            return ret;
        }

        if (weight_data.n != 1 || weight_data.elempack != 1 || (weight_data.elemsize != sizeof(float) && weight_data.elemsize != 2u))
        {
            NCNN_LOGE("  *  CUDA Convolution3D forward failed  invalid pack1 filter storage");
            return -1;
        }

        // ModelBin may return a temporary view with no trailing alignment.
        // Keep the logical vector alive until the storage options are known.
        Mat weights = weight_data.dims == 1 ? weight_data : weight_data.reshape(weight_data_size);
        if (weights.empty() || weights.w != weight_data_size)
        {
            NCNN_LOGE("  *  CUDA Convolution3D forward failed  invalid filter count");
            return -100;
        }
        if (!weights.refcount)
        {
            Mat copy(weights.w, weights.elemsize);
            if (copy.empty())
            {
                NCNN_LOGE("  *  CUDA Convolution3D forward failed  host filter allocation failed");
                return -100;
            }
            memcpy(copy.data, weights.data, (size_t)weights.w * weights.elemsize);
            weights = copy;
        }
        weights.cstep = weights.w;
        weight_data = weights;

        if (bias_term)
        {
            if (bias_data.n != 1 || bias_data.elempack != 1 || bias_data.elemsize != sizeof(float))
            {
                NCNN_LOGE("  *  CUDA Convolution3D forward failed  expected FP32 pack1 bias");
                return -1;
            }
            Mat bias = bias_data.dims == 1 ? bias_data : bias_data.reshape(num_output);
            if (bias.empty() || bias.w != num_output)
            {
                NCNN_LOGE("  *  CUDA Convolution3D forward failed  invalid bias count");
                return -100;
            }
            bias.cstep = bias.w;
            bias_blob = CudaMat(bias);
            if (bias_blob.empty())
            {
                NCNN_LOGE("  *  CUDA Convolution3D forward failed  bias upload returned empty");
                return -100;
            }
        }
        bias_data.release();
        if (!cublas_handle)
            cublas_handle = convolution3d_cuda_create_cublas_handle();
        if (!cublas_handle)
        {
            NCNN_LOGE("  *  CUDA Convolution3D forward failed  cannot create cuBLAS handle");
            return -1;
        }

        return 0;
    }

    Convolution3D_cuda::Storage Convolution3D_cuda::pipeline_storage(const Option& opt)
    {
        if (opt.use_bf16_storage)
            return WeightBF16;

        // Option defaults to FP16 storage. As in Gemm, require explicit
        // pack1 options to select FP16 filters instead of the FP32 default.
        if (opt.use_fp16_storage && !opt.use_packing_layout && !opt.use_fp16_packed)
            return WeightFP16;
        return WeightFP32;
    }

    int Convolution3D_cuda::prepare_weights(Storage storage) const
    {
        if (storage == weight_storage)
            return 0;
        if (weight_data.empty() || (weight_data.elemsize == 2u && (storage == WeightFP32 || weight_storage != Unprepared)))
        {
            NCNN_LOGE("  *  CUDA Convolution3D forward failed  incompatible filter storage, reload the model");
            return -1;
        }

        CudaMat weights;
        if (storage != WeightFP32 && weight_data.elemsize == sizeof(float))
        {
            const int ret = convolution3d_cuda_upload_weights16(weight_data, weights, storage == WeightBF16);
            if (ret != 0)
                return ret;
        }
        else
        {
            weights = CudaMat(weight_data);
            if (weights.empty())
            {
                NCNN_LOGE("  *  CUDA Convolution3D forward failed  filter upload returned empty");
                return -100;
            }
        }

        weight_winograd_blob.release();
        weight_blob = weights;
        weight_storage = storage;
        return 0;
    }

    int Convolution3D_cuda::create_pipeline(const Option& opt)
    {
        const int ret = prepare_weights(pipeline_storage(opt));
        if (ret != 0)
            return ret;
        weight_data.release();
        return 0;
    }

    int Convolution3D_cuda::upload_model(const Option& opt)
    {
        (void)opt;
        return 0;
    }

    int Convolution3D_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const
    {
        NCNN_LOGE(
            "  *  Running CUDA Convolution3D forward  kernel=%dx%dx%d stride=%dx%dx%d dilation=%dx%dx%d pad=%d,%d,%d,%d,%d,%d bias=%d activation=%d",
            kernel_w, kernel_h, kernel_d,
            stride_w, stride_h, stride_d,
            dilation_w, dilation_h, dilation_d,
            pad_left, pad_right, pad_top, pad_bottom, pad_front, pad_behind,
            bias_term, activation_type);

        if (&input_blob == &output_blob)
        {
            NCNN_LOGE("  *  CUDA Convolution3D forward failed  input and output must be distinct");
            return -1;
        }

        if (input_blob.empty() || input_blob.dims != 4 || num_output <= 0 ||
            (int64_t)input_blob.c * kernel_w * kernel_h * kernel_d * num_output != weight_data_size)
        {
            NCNN_LOGE("  *  CUDA Convolution3D forward failed  invalid input shape or channel count");
            return -1;
        }
        if (input_blob.elemsize != sizeof(float) && (input_blob.elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage)))
        {
            NCNN_LOGE("  *  CUDA Convolution3D forward failed  invalid input storage");
            return -1;
        }

        // Serialize direct weight selection with scratch-buffer submission.
        std::lock_guard<std::mutex> lock(submission_mutex);
        if (!weight_data.empty())
        {
            const int ret = prepare_weights(pipeline_storage(opt));
            if (ret != 0)
            {
                NCNN_LOGE("  *  CUDA Convolution3D forward failed  prepare_weights returned %d", ret);
                return ret;
            }
        }
        if (weight_blob.empty() || (bias_term && bias_blob.empty()) || !cublas_handle)
        {
            NCNN_LOGE("  *  CUDA Convolution3D forward failed  model is not ready");
            return -1;
        }

        int ret;
        const bool narrow = weight_storage == WeightFP16 || weight_storage == WeightBF16;
        if (input_blob.elemsize == 2u || narrow)
        {
            Option execution = opt;
            if (narrow)
            {
                if (input_blob.elemsize == 2u && opt.use_bf16_storage != (weight_storage == WeightBF16))
                {
                    NCNN_LOGE("  *  CUDA Convolution3D forward failed  mismatched 16-bit input and filter types");
                    return -1;
                }
                execution.use_bf16_storage = weight_storage == WeightBF16;
                execution.use_fp16_storage = weight_storage == WeightFP16;
            }
            ret = convolution3d_cuda_16bit(input_blob, output_blob, execution);
        }
        else
        {
            // Only unpooled scratch can be kept beyond the caller's allocator lifetime.
            CudaMat local_workspace;
            CudaMat& workspace = opt.workspace_cudaallocator ? local_workspace : workspace_blob;
            ret = convolution3d_cuda(
                input_blob, weight_blob, bias_blob, cublas_handle, num_output,
                kernel_w, kernel_h, kernel_d, dilation_w, dilation_h, dilation_d,
                stride_w, stride_h, stride_d, pad_left, pad_right, pad_top, pad_bottom,
                pad_front, pad_behind, pad_value, bias_term, activation_type, activation_params,
                output_blob, workspace, weight_winograd_blob, opt);
        }
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Convolution3D forward failed  %s returned %d", (input_blob.elemsize == 2u || narrow) ? "convolution3d_cuda_16bit" : "convolution3d_cuda", ret);
            return ret;
        }
        if (output_blob.empty() || !output_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Convolution3D forward failed  output_blob is empty");
            return -100;
        }

        NCNN_LOGE(
            "  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d",
            output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Convolution3D forward done");

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
