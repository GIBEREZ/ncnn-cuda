// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "unfold_cuda.h"

#if NCNN_CUDA

#include <limits.h>

namespace ncnn {

    static int unfold_axis(int length, int kernel, int dilation, int stride, int& before, int after, int same)
    {
        if (kernel <= 0 || dilation <= 0 || stride <= 0 || kernel - 1 > (INT_MAX - 1) / dilation)
            return 0;

        const int extent = (kernel - 1) * dilation + 1;
        if (same)
        {
            const int needed = extent - 1 - (length - 1) % stride;
            const int padding = needed > 0 ? needed : 0;
            before = same == -233 ? padding / 2 : padding - padding / 2;
            after = padding - before;
        }
        const long long padded = (long long)length + before + after;
        if (before < 0 || after < 0 || padded < extent || padded > INT_MAX)
            return 0;

        return ((int)padded - extent) / stride + 1;
    }

    Unfold_cuda::Unfold_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_int8_storage = true;
    }

    int Unfold_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Unfold forward  kernel=%dx%d dilation=%dx%d stride=%dx%d pad=%d,%d,%d,%d",
                  kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h, pad_left, pad_right, pad_top, pad_bottom);
        if (input_blob.empty() || !input_blob.gpu_data || input_blob.dims != 3)
        {
            NCNN_LOGE("  *  CUDA Unfold forward failed  expected a non-empty 3D input");
            return -1;
        }
        const bool use16 = input_blob.elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage);
        if (!use16 && input_blob.elemsize != sizeof(float) && input_blob.elemsize != 1u)
        {
            NCNN_LOGE("  *  CUDA Unfold forward failed  expected FP32, INT8 or enabled FP16/BF16 pack1 input");
            return -1;
        }

        const int same = (pad_left == -233 || pad_left == -234) && pad_left == pad_right
                         && pad_left == pad_top && pad_left == pad_bottom ? pad_left : 0;
        int left = pad_left;
        int top = pad_top;
        const int outw = unfold_axis(input_blob.w, kernel_w, dilation_w, stride_w, left, pad_right, same);
        const int outh = unfold_axis(input_blob.h, kernel_h, dilation_h, stride_h, top, pad_bottom, same);
        if (!outw || !outh || outw > INT_MAX / outh || kernel_w > INT_MAX / kernel_h / input_blob.c)
        {
            NCNN_LOGE("  *  CUDA Unfold forward failed  invalid kernel, stride, dilation, padding or output extent");
            return -1;
        }

        const int columns = outw * outh;
        const int rows = kernel_w * kernel_h * input_blob.c;
        const bool reuse = output_blob.dims == 2 && output_blob.w == columns && output_blob.h == rows
                           && output_blob.elemsize == input_blob.elemsize && output_blob.allocator == opt.blob_cudaallocator
                           && output_blob.gpu_data && output_blob.gpu_data != input_blob.gpu_data;
        if (!reuse)
            output_blob.create(columns, rows, input_blob.elemsize, opt.blob_cudaallocator);
        if (output_blob.empty() || !output_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Unfold forward failed  output allocation failed");
            return -100;
        }

        const unsigned short pad_value16 = use16 ? (opt.use_bf16_storage ? float32_to_bfloat16(pad_value) : float32_to_float16(pad_value)) : 0;
        const int ret = unfold_cuda(input_blob, output_blob, *this, outw, left, top, pad_value16, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Unfold forward failed  unfold_cuda returned %d", ret);
            return ret;
        }
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Unfold forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
