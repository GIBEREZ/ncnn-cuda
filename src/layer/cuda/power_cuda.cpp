// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "power_cuda.h"

#if NCNN_CUDA

#include <limits.h>
#include <stdint.h>

namespace ncnn {

    Power_cuda::Power_cuda()
        : power(1.f), scale(1.f), shift(0.f)
    {
        one_blob_only = true;
        support_inplace = true;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Power_cuda::load_param(const ParamDict& pd)
    {
        power = pd.get(0, 1.f);
        scale = pd.get(1, 1.f);
        shift = pd.get(2, 0.f);
        return 0;
    }

    static bool valid_power_layout(const CudaMat& m)
    {
        if (m.dims < 1 || m.dims > 4 || m.w <= 0 || m.h <= 0 || m.d <= 0 || m.c <= 0)
            return false;
        if ((m.dims == 1 && m.h != 1) || (m.dims < 3 && m.c != 1) || (m.dims < 4 && m.d != 1))
            return false;
        if (m.w > INT_MAX / m.h / m.d)
            return false;

        // A view may omit the last channel's trailing padding.
        const size_t plane = (size_t)m.w * m.h * m.d;
        if (m.c > 1 && (m.cstep < plane || m.cstep > (INT_MAX - plane) / (m.c - 1)))
            return false;
        return (m.c - 1) * m.cstep + plane <= m.alloc_bytes / m.elemsize;
    }

    static int check_power_input(const CudaMat& input_blob, const Option& opt, const char* path)
    {
        if (input_blob.empty() || !input_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Power %s failed  input_blob is empty", path);
            return -100;
        }
        if (input_blob.elemsize != 4u && !(input_blob.elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage)))
        {
            NCNN_LOGE("  *  CUDA Power %s failed  expected FP32 or enabled FP16 or BF16 storage", path);
            return -1;
        }
        if (!valid_power_layout(input_blob))
        {
            NCNN_LOGE("  *  CUDA Power %s failed  invalid input shape, channel stride or allocation size", path);
            return -1;
        }
        return 0;
    }

    static bool can_reuse_output(const CudaMat& src, const CudaMat& dst, const Option& opt)
    {
        if (!dst.gpu_data || !dst.refcount || dst.allocator != opt.blob_cudaallocator || NCNN_XADD(dst.refcount, 0) != 1
            || dst.dims != src.dims || dst.w != src.w || dst.h != src.h || dst.d != src.d || dst.c != src.c
            || dst.elemsize != src.elemsize || !valid_power_layout(dst))
            return false;

        const uintptr_t a = (uintptr_t)src.gpu_data;
        const uintptr_t b = (uintptr_t)dst.gpu_data;
        return a <= b ? b - a >= src.alloc_bytes : a - b >= dst.alloc_bytes;
    }

    int Power_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Power forward  power=%.4f scale=%.4f shift=%.4f", power, scale, shift);
        const int check = check_power_input(input_blob, opt, "forward");
        if (check != 0)
            return check;

        // Keep the old output alive until submission if it owns an input view.
        const bool reuse = &input_blob == &output_blob || can_reuse_output(input_blob, output_blob, opt);
        CudaMat fresh;
        CudaMat& dst = reuse ? output_blob : fresh;
        if (!reuse)
            dst.create_like(input_blob, opt.blob_cudaallocator);
        if (dst.empty() || !dst.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Power forward failed  output allocation failed");
            return -100;
        }

        const int ret = power_cuda(input_blob, dst, power, scale, shift, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Power forward failed  power_cuda returned %d", ret);
            return ret;
        }

        if (!reuse)
            output_blob = fresh;
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Power forward done");
        return 0;
    }

    int Power_cuda::forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Power inplace  power=%.4f scale=%.4f shift=%.4f", power, scale, shift);
        const int check = check_power_input(input_blob, opt, "inplace");
        if (check != 0)
            return check;

        const int ret = power_cuda(input_blob, input_blob, power, scale, shift, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Power inplace failed  power_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims);
        NCNN_LOGE("  *  CUDA Power inplace done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
