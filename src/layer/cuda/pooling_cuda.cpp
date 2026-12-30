// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "pooling_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    static bool pooling_output_matches(const CudaMat& blob, const CudaMat& input, CudaAllocator* allocator, int dims, int w, int h, int c)
    {
        return !blob.empty() && blob.dims == dims && blob.w == w && blob.h == h && blob.c == c
               && blob.elemsize == input.elemsize && blob.allocator == allocator && blob.gpu_data != input.gpu_data;
    }

    static void pooling_padding(const Pooling& layer, int w, int h, PoolingCudaPadding& padding)
    {
        padding.left = layer.pad_left;
        padding.right = layer.pad_right;
        padding.top = layer.pad_top;
        padding.bottom = layer.pad_bottom;

        if (layer.pad_mode == 0)
        {
            const int wtail = (w + layer.pad_left + layer.pad_right - layer.kernel_w) % layer.stride_w;
            const int htail = (h + layer.pad_top + layer.pad_bottom - layer.kernel_h) % layer.stride_h;
            if (wtail != 0)
                padding.wtail = layer.stride_w - wtail;
            if (htail != 0)
                padding.htail = layer.stride_h - htail;
            padding.right += padding.wtail;
            padding.bottom += padding.htail;
        }
        else if (layer.pad_mode == 2 || layer.pad_mode == 3)
        {
            const int wpad = layer.kernel_w + (w - 1) / layer.stride_w * layer.stride_w - w;
            const int hpad = layer.kernel_h + (h - 1) / layer.stride_h * layer.stride_h - h;
            if (wpad <= 0 && hpad <= 0)
            {
                // CPU make_padding keeps the input unchanged when neither axis needs a border.
                padding.left = padding.right = padding.top = padding.bottom = 0;
            }
            else if (layer.pad_mode == 2)
            {
                padding.left = wpad / 2;
                padding.right = wpad - wpad / 2;
                padding.top = hpad / 2;
                padding.bottom = hpad - hpad / 2;
            }
            else
            {
                padding.left = wpad - wpad / 2;
                padding.right = wpad / 2;
                padding.top = hpad - hpad / 2;
                padding.bottom = hpad / 2;
            }
        }
    }

    Pooling_cuda::Pooling_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Pooling_cuda::load_param(const ParamDict& pd)
    {
        const int ret = Pooling::load_param(pd);
        support_int8_storage = ret == 0 && pooling_type == PoolMethod_MAX;
        return ret;
    }

    int Pooling_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Pooling forward  type=%d kernel=%dx%d stride=%dx%d pad=%d,%d,%d,%d mode=%d include_pad=%d global=%d adaptive=%d out=%dx%d",
                  pooling_type, kernel_w, kernel_h, stride_w, stride_h, pad_left, pad_right, pad_top, pad_bottom,
                  pad_mode, avgpool_count_include_pad, global_pooling, adaptive_pooling, out_w, out_h);
        const bool bytes = input_blob.elemsize == 1u && opt.use_int8_storage && pooling_type == PoolMethod_MAX;
        const bool narrow = input_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage);
        if (input_blob.empty() || !input_blob.gpu_data || (!bytes && !narrow && input_blob.elemsize != 4u))
        {
            NCNN_LOGE("  *  CUDA Pooling forward failed  empty input or unsupported storage");
            return -1;
        }

        const int w = input_blob.w;
        const int h = input_blob.h;
        const int channels = input_blob.c;
        PoolingCudaPadding padding = {};
        int outw = channels;
        int outh = 1;
        if (!global_pooling && adaptive_pooling)
        {
            outw = out_w == -233 ? w : out_w;
            outh = out_h == -233 ? h : out_h;
        }
        else if (!global_pooling)
        {
            if (kernel_w <= 0 || kernel_h <= 0 || stride_w <= 0 || stride_h <= 0)
            {
                NCNN_LOGE("  *  CUDA Pooling forward failed  invalid kernel or stride");
                return -1;
            }
            pooling_padding(*this, w, h, padding);
            outw = (w + padding.left + padding.right - kernel_w) / stride_w + 1;
            outh = (h + padding.top + padding.bottom - kernel_h) / stride_h + 1;
        }

        if (outw <= 0 || outh <= 0)
        {
            NCNN_LOGE("  *  CUDA Pooling forward failed  invalid output shape %dx%d", outw, outh);
            return -100;
        }
        if (!global_pooling && adaptive_pooling && outw == w && outh == h)
        {
            output_blob = input_blob;
        }
        else
        {
            if (!pooling_output_matches(output_blob, input_blob, opt.blob_cudaallocator, global_pooling ? 1 : 3, outw, outh, global_pooling ? 1 : channels))
            {
                if (global_pooling)
                    output_blob.create(channels, input_blob.elemsize, opt.blob_cudaallocator);
                else
                    output_blob.create(outw, outh, channels, input_blob.elemsize, opt.blob_cudaallocator);
            }
            if (output_blob.empty())
            {
                NCNN_LOGE("  *  CUDA Pooling forward failed  output allocation failed");
                return -100;
            }

            const int ret = pooling_cuda(*this, input_blob, output_blob, padding, cmd, opt);
            if (ret != 0)
            {
                NCNN_LOGE("  *  CUDA Pooling forward failed  pooling_cuda returned %d", ret);
                return ret;
            }
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Pooling forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
