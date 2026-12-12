// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "interp_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime_api.h>

namespace ncnn {

    static Mat cuda_blob_shape(const CudaMat& blob)
    {
        if (blob.dims == 1)
            return Mat(blob.w, (void*)0, blob.elemsize);
        if (blob.dims == 2)
            return Mat(blob.w, blob.h, (void*)0, blob.elemsize);
        if (blob.dims == 3)
            return Mat(blob.w, blob.h, blob.c, (void*)0, blob.elemsize);
        if (blob.dims == 4)
            return Mat(blob.w, blob.h, blob.d, blob.c, (void*)0, blob.elemsize);
        return Mat();
    }

    Interp_cuda::Interp_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Interp_cuda::load_param(const ParamDict& pd)
    {
        const int ret = Interp::load_param(pd);
        if (ret != 0)
            return ret;

        support_cuda = true;
        return 0;
    }

    int Interp_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const
    {
        int w = input_blob.w;
        int h = input_blob.h;

        int outw = output_width;
        int outh = output_height;
        if (input_blob.dims == 1)
        {
            w = 1;
            h = 1;
        }
        if (outw == 0 || outh == 0)
        {
            outw = static_cast<int>(w * width_scale);
            outh = static_cast<int>(h * height_scale);
        }
        if (!size_expr.empty())
        {
            std::vector<Mat> bottom_blob_shapes(1);
            bottom_blob_shapes[0] = cuda_blob_shape(input_blob);
            if (eval_size_expr(bottom_blob_shapes, outw, outh) != 0)
            {
                NCNN_LOGE("  *  CUDA Interp forward failed  could not evaluate size expression");
                return -1;
            }
        }

        return run(input_blob, output_blob, outw, outh, opt);
    }

    int Interp_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const
    {
        if (input_blobs.empty())
        {
            NCNN_LOGE("  *  CUDA Interp forward failed  missing input");
            return -100;
        }

        const CudaMat& input_blob = input_blobs[0];

        int outw = output_width;
        int outh = output_height;
        if (input_blobs.size() > 1)
        {
            outw = input_blobs[1].w;
            outh = input_blobs[1].h;
        }

        if (!size_expr.empty())
        {
            std::vector<Mat> bottom_blob_shapes(input_blobs.size());
            for (size_t i = 0; i < input_blobs.size(); i++)
                bottom_blob_shapes[i] = cuda_blob_shape(input_blobs[i]);

            if (eval_size_expr(bottom_blob_shapes, outw, outh) != 0)
            {
                NCNN_LOGE("  *  CUDA Interp forward failed  could not evaluate size expression");
                return -1;
            }
        }

        int w = input_blob.w;
        int h = input_blob.h;
        if (input_blob.dims == 1)
        {
            w = 1;
            h = 1;
        }
        if (outw == 0 || outh == 0)
        {
            outw = static_cast<int>(w * width_scale);
            outh = static_cast<int>(h * height_scale);
        }

        output_blobs.resize(1);
        return run(input_blob, output_blobs[0], outw, outh, opt);
    }

    static float interp_compute_scale(int src, int dst, float user_scale, bool explicit_size, int resize_type, int align_corner)
    {
        float scale = explicit_size ? src / (float)dst : 1.f / user_scale;

        if (resize_type == 2 && src == dst)
            scale = 1.f;
        if (resize_type != 1 && align_corner)
            scale = dst > 1 ? (src - 1) / (float)(dst - 1) : 0.f;

        return scale;
    }

    int Interp_cuda::run(const CudaMat& bottom, CudaMat& top, int outw, int outh, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Interp forward  resize_type=%d width_scale=%g height_scale=%g target=%dx%d align_corner=%d",
                  resize_type, width_scale, height_scale, outw, outh, align_corner);
        const int dims = bottom.dims;
        const bool use16 = bottom.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage);
        if (bottom.empty() || !bottom.gpu_data || (bottom.elemsize != sizeof(float) && !use16)
            || dims < 1 || dims > 3 || (dims == 1 && bottom.c != 1) || outw <= 0 || outh <= 0)
        {
            NCNN_LOGE("  *  CUDA Interp forward failed  invalid input or output shape (dims=%d elemsize=%zu target=%dx%d)", dims, bottom.elemsize, outw, outh);
            return -100;
        }

        if (dims != 1 && is_identity_resize(bottom.w, bottom.h, outw, outh, dims))
        {
            top = bottom;
        }
        else
        {
            if (dims != 1 && (resize_type < 1 || resize_type > 3))
            {
                NCNN_LOGE("  *  CUDA Interp forward failed  unsupported resize_type=%d", resize_type);
                return -1;
            }

            const int outdims = dims == 2 ? 2 : 3;
            const int output_h = dims == 2 ? bottom.h : outh;
            const int channels = dims == 1 ? bottom.w : bottom.c;
            CudaAllocator* allocator = opt.blob_cudaallocator;
            if (!allocator && opt.use_local_pool_allocator)
            {
                int device;
                const cudaError_t err = cudaGetDevice(&device);
                if (err != cudaSuccess)
                {
                    NCNN_LOGE("  *  CUDA Interp forward failed  cudaGetDevice  %s", cudaGetErrorString(err));
                    return -1;
                }
                allocator = CudaAllocator::get_device_pool(device);
            }
            const bool reuse = !top.empty() && top.gpu_data && top.gpu_data != bottom.gpu_data
                               && top.dims == outdims && top.w == outw && top.h == output_h
                               && top.c == channels && top.elemsize == bottom.elemsize && top.allocator == allocator;
            // Keep aliased input storage alive until the kernel has been submitted.
            CudaMat fresh;
            CudaMat& output = reuse ? top : fresh;
            if (!reuse)
            {
                if (outdims == 2)
                    output.create(outw, output_h, bottom.elemsize, allocator);
                else
                    output.create(outw, output_h, channels, bottom.elemsize, allocator);
                if (output.empty() || !output.gpu_data)
                {
                    NCNN_LOGE("  *  CUDA Interp forward failed  output allocation failed w=%d,h=%d,c=%d", outw, output_h, channels);
                    return -100;
                }
            }

            const bool reference_size = dynamic_target_size || !size_expr.empty();
            const float sx = dims == 1 ? 1.f : interp_compute_scale(bottom.w, outw, width_scale, output_width || reference_size, resize_type, align_corner);
            const float sy = dims != 3 ? 1.f : interp_compute_scale(bottom.h, outh, height_scale, output_height || reference_size, resize_type, align_corner);
            const int err = interp_cuda(bottom, output, resize_type, sx, sy, align_corner, opt.use_bf16_storage);
            if (err != 0)
            {
                NCNN_LOGE("  *  CUDA Interp forward failed  kernel launch failed  %s", cudaGetErrorString(static_cast<cudaError_t>(err)));
                return -1;
            }
            if (!reuse)
                top = fresh;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", top.w, top.h, top.d, top.c, top.dims);
        NCNN_LOGE("  *  CUDA Interp forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
