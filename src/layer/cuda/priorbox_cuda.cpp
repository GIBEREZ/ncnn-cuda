// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "priorbox_cuda.h"

#if NCNN_CUDA

#include <math.h>

#ifndef NCNN_PRIORBOX_CUDA_DEBUG
#define NCNN_PRIORBOX_CUDA_DEBUG 0
#endif

namespace ncnn {

PriorBox_cuda::PriorBox_cuda()
{
    support_inplace = false;
    support_cuda = true;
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

    min_sizes_gpu = CudaMat(min_sizes);
    if (min_sizes_gpu.empty())
    {
        NCNN_LOGE("  *  CUDA PriorBox load_param failed to upload min_sizes");
        return -100;
    }

    if (!max_sizes.empty())
    {
        max_sizes_gpu = CudaMat(max_sizes);
        if (max_sizes_gpu.empty())
        {
            NCNN_LOGE("  *  CUDA PriorBox load_param failed to upload max_sizes");
            return -100;
        }
    }

    if (!aspect_ratios.empty())
    {
        aspect_ratios_gpu = CudaMat(aspect_ratios);
        if (aspect_ratios_gpu.empty())
        {
            NCNN_LOGE("  *  CUDA PriorBox load_param failed to upload aspect_ratios");
            return -100;
        }
    }

    return 0;
}

int PriorBox_cuda::forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& /*opt*/) const
{
    if (bottom_blobs.empty() || bottom_blobs[0].empty())
    {
        NCNN_LOGE("  *  CUDA PriorBox forward failed because input_blob is empty");
        return -100;
    }
    if (top_blobs.empty())
    {
        NCNN_LOGE("  *  CUDA PriorBox forward failed because output_blob is missing");
        return -100;
    }
    if (min_sizes_gpu.empty() || min_sizes_gpu.gpu_data == 0)
    {
        NCNN_LOGE("  *  CUDA PriorBox forward failed because min_sizes is not uploaded");
        return -100;
    }

    const CudaMat& feature_blob = bottom_blobs[0];
    const int w = feature_blob.w;
    const int h = feature_blob.h;
    if (w <= 0 || h <= 0)
    {
        NCNN_LOGE("  *  CUDA PriorBox forward failed because input spatial shape is invalid");
        return -1;
    }

    const bool mxnet_style = bottom_blobs.size() == 1 && image_width == -233 && image_height == -233 && max_sizes.empty();

#if NCNN_PRIORBOX_CUDA_DEBUG
    NCNN_LOGE("  *  Running CUDA PriorBox forward  w=%d,h=%d,inputs=%zu,image_width=%d,image_height=%d,step_width=%f,step_height=%f,offset=%f,flip=%d,clip=%d,step_mmdetection=%d,center_mmdetection=%d,mxnet=%d",
              w, h, bottom_blobs.size(), image_width, image_height, step_width, step_height, offset, flip, clip,
              (int)step_mmdetection, (int)center_mmdetection, (int)mxnet_style);
#endif

    int image_w = image_width;
    int image_h = image_height;
    float resolved_step_w = step_width;
    float resolved_step_h = step_height;
    int num_prior = 0;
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
        num_prior = num_sizes - 1 + num_ratios;
        output_dims = 1;
    }
    else
    {
        if (image_w == -233 || image_h == -233)
        {
            if (bottom_blobs.size() < 2 || bottom_blobs[1].empty())
            {
                NCNN_LOGE("  *  CUDA PriorBox forward failed because image dimension input is missing");
                return -100;
            }
            if (image_w == -233)
                image_w = bottom_blobs[1].w;
            if (image_h == -233)
                image_h = bottom_blobs[1].h;
        }
        if (image_w <= 0 || image_h <= 0)
        {
            NCNN_LOGE("  *  CUDA PriorBox forward failed because image dimensions are invalid");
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
        num_prior = num_min_size * num_aspect_ratio + num_min_size + num_max_size;
        if (flip)
            num_prior += num_min_size * num_aspect_ratio;
        output_dims = 2;
    }

    if (num_prior <= 0)
    {
        NCNN_LOGE("  *  CUDA PriorBox forward failed because prior count is invalid");
        return -1;
    }

    const long long output_elements = (long long)4 * w * h * num_prior;
    if (output_elements <= 0 || output_elements > 2147483647LL)
    {
        NCNN_LOGE("  *  CUDA PriorBox forward failed because output size overflows");
        return -1;
    }
    output_width = (int)output_elements;

    CudaMat& top_blob = top_blobs[0];
    const bool reuse_output = output_dims == 1
                              ? top_blob.dims == 1 && top_blob.w == output_width && top_blob.elemsize == 4u && top_blob.gpu_data != 0
                              : top_blob.dims == 2 && top_blob.w == output_width && top_blob.h == 2 && top_blob.elemsize == 4u && top_blob.gpu_data != 0;
    if (!reuse_output)
    {
        top_blob.release();
        if (output_dims == 1)
            top_blob.create(output_width, sizeof(float));
        else
            top_blob.create(output_width, 2, sizeof(float));
    }

    if (top_blob.empty() || top_blob.gpu_data == 0)
    {
        NCNN_LOGE("  *  CUDA PriorBox forward failed to allocate output_blob");
        return -100;
    }
    if ((!max_sizes_gpu.empty() && max_sizes_gpu.gpu_data == 0)
            || (!aspect_ratios.empty() && aspect_ratios_gpu.gpu_data == 0))
    {
        NCNN_LOGE("  *  CUDA PriorBox forward failed because auxiliary parameters are not uploaded");
        return -100;
    }

    const int ret = priorbox_cuda(min_sizes_gpu, max_sizes_gpu, aspect_ratios_gpu, top_blob,
                                  w, h, image_w, image_h, resolved_step_w, resolved_step_h, offset, variances,
                                  flip, clip, center_mmdetection, mxnet_style);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA PriorBox forward failed to launch kernel ret=%d", ret);
        return ret;
    }

#if NCNN_PRIORBOX_CUDA_DEBUG
    NCNN_LOGE("  *  forward output_blob[0] w=%d,h=%d,d=%d,c=%d,dims=%d",
              top_blob.w, top_blob.h, top_blob.d, top_blob.c, top_blob.dims);
    NCNN_LOGE("  *  CUDA PriorBox forward done");
#endif

    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
