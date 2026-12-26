// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "priorbox_cuda.h"

#if NCNN_CUDA

#include <math.h>

namespace ncnn {

    PriorBox_cuda::PriorBox_cuda()
    {
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int PriorBox_cuda::load_param(const ParamDict& pd)
    {
        int ret = PriorBox::load_param(pd);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA PriorBox load_param failed ret=%d", ret);
            return ret;
        }

        min_sizes_gpu.release();
        max_sizes_gpu.release();
        aspect_ratios_gpu.release();

        if (min_sizes.empty())
        {
            NCNN_LOGE("  *  CUDA PriorBox load_param failed min_sizes is empty");
            return -1;
        }
        if (!max_sizes.empty() && max_sizes.w != min_sizes.w)
        {
            NCNN_LOGE("  *  CUDA PriorBox load_param failed max_sizes count does not match min_sizes");
            return -1;
        }

        return 0;
    }

    int PriorBox_cuda::upload_model(CudaTransfer& cmd, const Option& opt)
    {
        // The kernel reads FP32 sizes and ratios even when the output is 16-bit.
        Option upload_opt = opt;
        upload_opt.use_fp16_storage = false;
        upload_opt.use_bf16_storage = false;

        cmd.record_upload(min_sizes, min_sizes_gpu, upload_opt);
        if (min_sizes_gpu.empty())
        {
            NCNN_LOGE("  *  CUDA PriorBox upload_model failed to upload min_sizes");
            return -100;
        }

        if (!max_sizes.empty())
        {
            cmd.record_upload(max_sizes, max_sizes_gpu, upload_opt);
            if (max_sizes_gpu.empty())
            {
                NCNN_LOGE("  *  CUDA PriorBox upload_model failed to upload max_sizes");
                return -100;
            }
        }

        if (!aspect_ratios.empty())
        {
            cmd.record_upload(aspect_ratios, aspect_ratios_gpu, upload_opt);
            if (aspect_ratios_gpu.empty())
            {
                NCNN_LOGE("  *  CUDA PriorBox upload_model failed to upload aspect_ratios");
                return -100;
            }
        }

        return 0;
    }

    int PriorBox_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
    {
        if (input_blobs.empty() || input_blobs[0].empty())
        {
            NCNN_LOGE("  *  CUDA PriorBox forward failed  input_blob is empty");
            return -100;
        }
        if (output_blobs.empty())
        {
            NCNN_LOGE("  *  CUDA PriorBox forward failed  output_blob is missing");
            return -100;
        }
        if (min_sizes_gpu.empty() || min_sizes_gpu.gpu_data == 0)
        {
            NCNN_LOGE("  *  CUDA PriorBox forward failed  min_sizes is not uploaded");
            return -100;
        }

        const CudaMat& feature_blob = input_blobs[0];
        // PriorBox consumes only feature/image dimensions. Parameters stay in FP32.
        const bool use16 = feature_blob.elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage);
        if (feature_blob.elemsize != sizeof(float) && feature_blob.elemsize != 1u && !use16)
        {
            NCNN_LOGE("  *  CUDA PriorBox forward failed  unsupported feature storage elemsize=%zu", feature_blob.elemsize);
            return -1;
        }
        const size_t elemsize = use16 ? 2u : 4u;
        const int w = feature_blob.w;
        const int h = feature_blob.h;
        if (w <= 0 || h <= 0)
        {
            NCNN_LOGE("  *  CUDA PriorBox forward failed  input spatial shape is invalid");
            return -1;
        }

        const bool mxnet_style = input_blobs.size() == 1 && image_width == -233 && image_height == -233 && max_sizes.empty();

        NCNN_LOGE("  *  Running CUDA PriorBox forward  w=%d,h=%d,inputs=%zu,image_width=%d,image_height=%d,step_width=%f,step_height=%f,offset=%f,flip=%d,clip=%d,step_mmdetection=%d,center_mmdetection=%d,mxnet=%d",
                  w, h, input_blobs.size(), image_width, image_height, step_width, step_height, offset, flip, clip,
                  (int)step_mmdetection, (int)center_mmdetection, (int)mxnet_style);

        int image_w = image_width;
        int image_h = image_height;
        float resolved_step_w = step_width;
        float resolved_step_h = step_height;
        long long num_prior = 0;
        int output_width = 0;
        int output_dims = 0;

        if (mxnet_style)
        {
            if (resolved_step_w == -233.f)
                resolved_step_w = 1.f / (float)w;
            if (resolved_step_h == -233.f)
                resolved_step_h = 1.f / (float)h;

            const int num_sizes = min_sizes_gpu.w;
            const int num_ratios = aspect_ratios.w;
            if (num_ratios < 1)
            {
                NCNN_LOGE("  *  CUDA PriorBox forward failed  MXNet style requires at least one aspect ratio");
                return -1;
            }
            num_prior = (long long)num_sizes - 1 + num_ratios;
            output_dims = 1;
        }
        else
        {
            if (image_w == -233 || image_h == -233)
            {
                if (input_blobs.size() < 2 || input_blobs[1].empty())
                {
                    NCNN_LOGE("  *  CUDA PriorBox forward failed  image dimension input is missing");
                    return -100;
                }
                if (image_w == -233)
                    image_w = input_blobs[1].w;
                if (image_h == -233)
                    image_h = input_blobs[1].h;
            }
            if (image_w <= 0 || image_h <= 0)
            {
                NCNN_LOGE("  *  CUDA PriorBox forward failed  image dimensions are invalid");
                return -1;
            }

            if (resolved_step_w == -233.f)
            {
                resolved_step_w = (float)image_w / w;
                if (step_mmdetection)
                    resolved_step_w = ceilf((float)image_w / w);
            }
            if (resolved_step_h == -233.f)
            {
                resolved_step_h = (float)image_h / h;
                if (step_mmdetection)
                    resolved_step_h = ceilf((float)image_h / h);
            }

            const int num_min_size = min_sizes_gpu.w;
            const int num_max_size = max_sizes_gpu.w;
            const int num_aspect_ratio = aspect_ratios.w;
            num_prior = (long long)num_min_size * num_aspect_ratio + num_min_size + num_max_size;
            if (flip)
                num_prior += (long long)num_min_size * num_aspect_ratio;
            output_dims = 2;
        }

        if (num_prior <= 0)
        {
            NCNN_LOGE("  *  CUDA PriorBox forward failed  prior count is invalid");
            return -1;
        }

        if (num_prior > 2147483647LL / 4 / w / h)
        {
            NCNN_LOGE("  *  CUDA PriorBox forward failed  output size overflows");
            return -1;
        }
        output_width = (int)(4 * num_prior * w * h);

        CudaMat& output_blob = output_blobs[0];
        const bool reuse_output = output_blob.dims == output_dims && output_blob.w == output_width
                                  && (output_dims == 1 || output_blob.h == 2) && output_blob.elemsize == elemsize
                                  && output_blob.allocator == opt.blob_cudaallocator && output_blob.gpu_data
                                  && output_blob.gpu_data != feature_blob.gpu_data
                                  && (input_blobs.size() < 2 || output_blob.gpu_data != input_blobs[1].gpu_data);
        if (!reuse_output)
        {
            output_blob.release();
            if (output_dims == 1)
                output_blob.create(output_width, elemsize, opt.blob_cudaallocator);
            else
                output_blob.create(output_width, 2, elemsize, opt.blob_cudaallocator);
        }

        if (output_blob.empty() || output_blob.gpu_data == 0)
        {
            NCNN_LOGE("  *  CUDA PriorBox forward failed  could not allocate output_blob");
            return -100;
        }
        if ((!max_sizes.empty() && max_sizes_gpu.gpu_data == 0)
            || (!aspect_ratios.empty() && aspect_ratios_gpu.gpu_data == 0))
        {
            NCNN_LOGE("  *  CUDA PriorBox forward failed  auxiliary parameters are not uploaded");
            return -100;
        }

        const int ret = priorbox_cuda(min_sizes_gpu, max_sizes_gpu, aspect_ratios_gpu, output_blob,
                                      w, h, image_w, image_h, resolved_step_w, resolved_step_h, offset, variances,
                                      flip, clip, center_mmdetection, mxnet_style, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA PriorBox forward failed  priorbox_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob[0] w=%d,h=%d,d=%d,c=%d,dims=%d",
                  output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA PriorBox forward done");

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
