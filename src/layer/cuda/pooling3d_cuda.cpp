// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "pooling3d_cuda.h"

#if NCNN_CUDA

#include <limits.h>

namespace ncnn {

    Pooling3D_cuda::Pooling3D_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Pooling3D_cuda::load_param(const ParamDict& pd)
    {
        const int ret = Pooling3D::load_param(pd);
#if NCNN_INT8
        support_int8_storage = ret == 0 && pooling_type == PoolMethod_MAX;
#endif
        return ret;
    }

    static bool pool_axis(int input, int kernel, int stride, int before, int after, int mode,
                          int& origin, int& padded, int& size)
    {
        if (kernel <= 0 || stride <= 0 || mode < 0 || mode > 3)
            return false;
        int64_t extent = (int64_t)input + before + after;
        origin = before;
        if (mode >= 2)
        {
            const int64_t pad = (int64_t)kernel + (input - 1) / stride * stride - input;
            origin = pad <= 0 ? 0 : (int)(mode == 2 ? pad / 2 : pad - pad / 2);
            extent = input + (pad > 0 ? pad : 0);
        }
        else if (mode == 0)
        {
            const int tail = (int)((extent - kernel) % stride);
            if (tail)
                extent += stride - tail;
        }
        if (extent > INT_MAX || extent < kernel || origin < 0)
            return false;
        padded = (int)extent;
        size = (padded - kernel) / stride + 1;
        return true;
    }

    int Pooling3D_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Pooling3D forward  type=%d kernel=%dx%dx%d stride=%dx%dx%d mode=%d include_pad=%d global=%d adaptive=%d",
                  pooling_type, kernel_w, kernel_h, kernel_d, stride_w, stride_h, stride_d, pad_mode, avgpool_count_include_pad, global_pooling, adaptive_pooling);
        const bool bytes = input_blob.elemsize == 1u && support_int8_storage && opt.use_int8_storage;
        const bool narrow = input_blob.elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage);
        if (&input_blob == &output_blob || input_blob.empty() || input_blob.dims != 4
            || (input_blob.elemsize != 4u && !narrow && !bytes))
        {
            NCNN_LOGE("  *  CUDA Pooling3D forward failed  empty input, invalid shape, alias or storage");
            return -1;
        }
        if (pooling_type != PoolMethod_MAX && pooling_type != PoolMethod_AVE)
        {
            NCNN_LOGE("  *  CUDA Pooling3D forward failed  unsupported pooling method");
            return -1;
        }

        Pooling3DCudaWindow window = {};
        int outw = out_w == -233 ? input_blob.w : out_w;
        int outh = out_h == -233 ? input_blob.h : out_h;
        int outd = out_d == -233 ? input_blob.d : out_d;
        if (!global_pooling && !adaptive_pooling)
        {
            // The CPU splits depth as SAME_UPPER even for SAME_LOWER.
            const int depth_mode = pad_mode == 3 ? 2 : pad_mode;
            if (!pool_axis(input_blob.w, kernel_w, stride_w, pad_left, pad_right, pad_mode, window.left, window.padded_w, outw)
                || !pool_axis(input_blob.h, kernel_h, stride_h, pad_top, pad_bottom, pad_mode, window.top, window.padded_h, outh)
                || !pool_axis(input_blob.d, kernel_d, stride_d, pad_front, pad_behind, depth_mode, window.front, window.padded_d, outd))
            {
                NCNN_LOGE("  *  CUDA Pooling3D forward failed  invalid kernel, stride or padding");
                return -1;
            }
        }

        if (!global_pooling && adaptive_pooling && outw == input_blob.w && outh == input_blob.h && outd == input_blob.d)
        {
            output_blob = input_blob;
        }
        else
        {
            if (global_pooling)
                output_blob.create(input_blob.c, input_blob.elemsize, opt.blob_cudaallocator);
            else
                output_blob.create(outw, outh, outd, input_blob.c, input_blob.elemsize, opt.blob_cudaallocator);
            if (output_blob.empty())
            {
                NCNN_LOGE("  *  CUDA Pooling3D forward failed  output allocation failed");
                return -100;
            }

            const int ret = pooling3d_cuda(*this, input_blob, window, output_blob, cmd, opt);
            if (ret != 0)
            {
                NCNN_LOGE("  *  CUDA Pooling3D forward failed  pooling3d_cuda returned %d", ret);
                return ret;
            }
        }
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Pooling3D forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
