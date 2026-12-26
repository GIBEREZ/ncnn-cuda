// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "priorbox_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ncnn {

namespace {

__device__ __forceinline__ float priorbox_clip_value(float value, int clip)
{
    return clip ? fminf(fmaxf(value, 0.f), 1.f) : value;
}

__device__ __forceinline__ void priorbox_store4(float* dst, int index, float x, float y, float z, float w)
{
    reinterpret_cast<float4*>(dst)[index] = make_float4(x, y, z, w);
}

__device__ __forceinline__ void priorbox_store4(half* dst, int index, float x, float y, float z, float w)
{
    half2* pairs = reinterpret_cast<half2*>(dst + (size_t)index * 4);
    pairs[0] = __floats2half2_rn(x, y);
    pairs[1] = __floats2half2_rn(z, w);
}

__device__ __forceinline__ unsigned short priorbox_bf16(float value)
{
    // Match ncnn::float32_to_bfloat16, including ties.
    return (unsigned short)((__float_as_uint(value) + 0x8000u) >> 16);
}

__device__ __forceinline__ void priorbox_store4(unsigned short* dst, int index, float x, float y, float z, float w)
{
    reinterpret_cast<ushort4*>(dst)[index] = make_ushort4(priorbox_bf16(x), priorbox_bf16(y), priorbox_bf16(z), priorbox_bf16(w));
}

template<typename T>
__device__ __forceinline__ void priorbox_write_box(T* output_blob, T* variance_blob, int box_index,
                                                   float x1, float y1, float x2, float y2,
                                                   float variance0, float variance1, float variance2, float variance3)
{
    priorbox_store4(output_blob, box_index, x1, y1, x2, y2);
    if (variance_blob)
        priorbox_store4(variance_blob, box_index, variance0, variance1, variance2, variance3);
}

template<typename T>
__global__ void priorbox_caffe_kernel(T* output_blob,
                                      const float* min_sizes,
                                      const float* max_sizes,
                                      const float* aspect_ratios,
                                      float4 variances,
                                      int w,
                                      int h,
                                      float image_w,
                                      float image_h,
                                      float step_w,
                                      float step_h,
                                      float offset,
                                      int flip,
                                      int clip,
                                      int center_mmdetection,
                                      int num_min_size,
                                      int num_max_size,
                                      int num_aspect_ratio,
                                      int num_prior)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= w * h * num_min_size)
        return;

    const int min_size_index = index % num_min_size;
    const int position_index = index / num_min_size;
    const int x = position_index % w;
    const int y = position_index / w;

    float center_x = offset * step_w + x * step_w;
    float center_y = offset * step_h + y * step_h;
    if (center_mmdetection)
    {
        center_x = offset * (step_w - 1.f) + x * step_w;
        center_y = offset * (step_h - 1.f) + y * step_h;
    }

    const int group_prior_count = 1 + (num_max_size ? 1 : 0) + num_aspect_ratio * (flip ? 2 : 1);
    const int first_box_index = position_index * num_prior + min_size_index * group_prior_count;
    T* anchor_data = output_blob + (size_t)first_box_index * 4;
    T* variance_data = output_blob + (size_t)w * h * num_prior * 4 + (size_t)first_box_index * 4;
    int box_index = 0;

    const float min_size = min_sizes[min_size_index];

    float box_w = min_size * 0.5f;
    float box_h = min_size * 0.5f;
    priorbox_write_box(anchor_data, variance_data, box_index,
                       priorbox_clip_value((center_x - box_w) / image_w, clip),
                       priorbox_clip_value((center_y - box_h) / image_h, clip),
                       priorbox_clip_value((center_x + box_w) / image_w, clip),
                       priorbox_clip_value((center_y + box_h) / image_h, clip),
                       variances.x, variances.y, variances.z, variances.w);
    box_index++;

    if (num_max_size)
    {
        const float max_size = max_sizes[min_size_index];
        box_w = sqrtf(min_size * max_size) * 0.5f;
        box_h = box_w;
        priorbox_write_box(anchor_data, variance_data, box_index,
                           priorbox_clip_value((center_x - box_w) / image_w, clip),
                           priorbox_clip_value((center_y - box_h) / image_h, clip),
                           priorbox_clip_value((center_x + box_w) / image_w, clip),
                           priorbox_clip_value((center_y + box_h) / image_h, clip),
                           variances.x, variances.y, variances.z, variances.w);
        box_index++;
    }

    for (int p = 0; p < num_aspect_ratio; p++)
    {
        const float sqrt_ar = sqrtf(aspect_ratios[p]);
        box_w = min_size * sqrt_ar * 0.5f;
        box_h = min_size / sqrt_ar * 0.5f;
        priorbox_write_box(anchor_data, variance_data, box_index,
                           priorbox_clip_value((center_x - box_w) / image_w, clip),
                           priorbox_clip_value((center_y - box_h) / image_h, clip),
                           priorbox_clip_value((center_x + box_w) / image_w, clip),
                           priorbox_clip_value((center_y + box_h) / image_h, clip),
                           variances.x, variances.y, variances.z, variances.w);
        box_index++;

        if (flip)
        {
            const float flipped_box_w = box_h;
            const float flipped_box_h = box_w;
            priorbox_write_box(anchor_data, variance_data, box_index,
                               priorbox_clip_value((center_x - flipped_box_w) / image_w, clip),
                               priorbox_clip_value((center_y - flipped_box_h) / image_h, clip),
                               priorbox_clip_value((center_x + flipped_box_w) / image_w, clip),
                               priorbox_clip_value((center_y + flipped_box_h) / image_h, clip),
                               variances.x, variances.y, variances.z, variances.w);
            box_index++;
        }
    }
}

template<typename T>
__global__ void priorbox_mxnet_kernel(T* output_blob,
                                      const float* min_sizes,
                                      const float* aspect_ratios,
                                      int w,
                                      int h,
                                      float step_w,
                                      float step_h,
                                      float offset,
                                      int clip,
                                      int num_sizes,
                                      int num_ratios,
                                      int num_prior)
{
    const int position_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (position_index >= w * h)
        return;

    const int x = position_index % w;
    const int y = position_index / w;
    const float center_x = (x + offset) * step_w;
    const float center_y = (y + offset) * step_h;
    T* anchor_data = output_blob + (size_t)position_index * num_prior * 4;

    for (int k = 0; k < num_sizes; k++)
    {
        const float size = min_sizes[k];
        const float half_w = size * h / w * 0.5f;
        const float half_h = size * 0.5f;
        priorbox_write_box<T>(anchor_data, nullptr, k,
                           priorbox_clip_value(center_x - half_w, clip),
                           priorbox_clip_value(center_y - half_h, clip),
                           priorbox_clip_value(center_x + half_w, clip),
                           priorbox_clip_value(center_y + half_h, clip),
                           0.f, 0.f, 0.f, 0.f);
    }

    const float size = min_sizes[0];
    for (int p = 1; p < num_ratios; p++)
    {
        const float ratio = sqrtf(aspect_ratios[p]);
        const float half_w = size * h / w * ratio * 0.5f;
        const float half_h = size / ratio * 0.5f;
        priorbox_write_box<T>(anchor_data, nullptr, num_sizes - 1 + p,
                           priorbox_clip_value(center_x - half_w, clip),
                           priorbox_clip_value(center_y - half_h, clip),
                           priorbox_clip_value(center_x + half_w, clip),
                           priorbox_clip_value(center_y + half_h, clip),
                           0.f, 0.f, 0.f, 0.f);
    }
}

template<typename T>
static int launch_priorbox(const CudaMat& min_sizes, const CudaMat& max_sizes, const CudaMat& aspect_ratios,
                           CudaMat& output_blob, int w, int h, int image_w, int image_h,
                           float step_w, float step_h, float offset, const float variances[4],
                           int flip, int clip, int center_mmdetection, bool mxnet_style, cudaStream_t stream)
{
    const float* min_sizes_ptr = static_cast<const float*>(min_sizes.gpu_data);
    const float* max_sizes_ptr = max_sizes.empty() ? 0 : static_cast<const float*>(max_sizes.gpu_data);
    const float* aspect_ratios_ptr = aspect_ratios.empty() ? 0 : static_cast<const float*>(aspect_ratios.gpu_data);
    T* top_blob_ptr = static_cast<T*>(output_blob.gpu_data);
    if (!min_sizes_ptr || !top_blob_ptr)
        return -1;
    if (!max_sizes.empty() && !max_sizes_ptr)
        return -1;
    if (!aspect_ratios.empty() && !aspect_ratios_ptr)
        return -1;

    const int threads_per_block = 256;
    if (mxnet_style)
    {
        const int num_sizes = min_sizes.w;
        const int num_ratios = aspect_ratios.w;
        const int num_prior = num_sizes - 1 + num_ratios;
        if (num_sizes <= 0 || num_ratios <= 0 || num_prior <= 0
                || output_blob.dims != 1 || output_blob.w != 4 * w * h * num_prior)
            return -1;

        const int position_count = w * h;
        const int blocks_per_grid = (position_count + threads_per_block - 1) / threads_per_block;
        priorbox_mxnet_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            top_blob_ptr, min_sizes_ptr, aspect_ratios_ptr, w, h, step_w, step_h, offset, clip,
            num_sizes, num_ratios, num_prior);
    }
    else
    {
        const int num_min_size = min_sizes.w;
        const int num_max_size = max_sizes.w;
        const int num_aspect_ratio = aspect_ratios.w;
        int num_prior = num_min_size * num_aspect_ratio + num_min_size + num_max_size;
        if (flip)
            num_prior += num_min_size * num_aspect_ratio;

        if (num_min_size <= 0 || (num_max_size && num_max_size != num_min_size) || num_prior <= 0
                || output_blob.dims != 2 || output_blob.w != 4 * w * h * num_prior || output_blob.h != 2)
            return -1;

        const float4 variances_gpu = make_float4(variances[0], variances[1], variances[2], variances[3]);
        const int index_count = w * h * num_min_size;
        const int blocks_per_grid = (index_count + threads_per_block - 1) / threads_per_block;
        priorbox_caffe_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            top_blob_ptr, min_sizes_ptr, max_sizes_ptr, aspect_ratios_ptr, variances_gpu,
            w, h, (float)image_w, (float)image_h, step_w, step_h, offset, flip, clip, center_mmdetection,
            num_min_size, num_max_size, num_aspect_ratio, num_prior);
    }

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA PriorBox forward failed  kernel launch failed  %s", cudaGetErrorString(err));
        return -1;
    }

    return 0;
}

} // namespace

int priorbox_cuda(const CudaMat& min_sizes, const CudaMat& max_sizes, const CudaMat& aspect_ratios,
                  CudaMat& output_blob, int w, int h, int image_w, int image_h,
                  float step_w, float step_h, float offset, const float variances[4],
                  int flip, int clip, int center_mmdetection, bool mxnet_style, CudaCompute& cmd, const Option& opt)
{
    cudaStream_t stream = nullptr;
    const int ret = cmd.get_stream(stream);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA PriorBox forward failed  get_stream returned %d", ret);
        return ret;
    }

    if (output_blob.elemsize == 2u)
    {
        if (opt.use_bf16_storage)
            return launch_priorbox<unsigned short>(min_sizes, max_sizes, aspect_ratios, output_blob, w, h, image_w, image_h,
                                                   step_w, step_h, offset, variances, flip, clip, center_mmdetection, mxnet_style, stream);
        return launch_priorbox<half>(min_sizes, max_sizes, aspect_ratios, output_blob, w, h, image_w, image_h,
                                     step_w, step_h, offset, variances, flip, clip, center_mmdetection, mxnet_style, stream);
    }
    return launch_priorbox<float>(min_sizes, max_sizes, aspect_ratios, output_blob, w, h, image_w, image_h,
                                  step_w, step_h, offset, variances, flip, clip, center_mmdetection, mxnet_style, stream);
}

} // namespace ncnn

#endif // NCNN_CUDA
