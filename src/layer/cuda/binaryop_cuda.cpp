// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "binaryop_cuda.h"

#if NCNN_CUDA

#include <algorithm>
#include <limits.h>
#include <stdint.h>

namespace ncnn {

    static bool binaryop_supported(int op_type)
    {
        return op_type >= BinaryOp::Operation_ADD && op_type <= BinaryOp::Operation_RREMAINDER;
    }

    static bool binaryop_valid_input(const CudaMat& a, const Option& opt)
    {
        if (a.empty() || !a.gpu_data || a.dims < 1 || a.dims > 4 || a.w <= 0 || a.h <= 0 || a.d <= 0 || a.c <= 0)
            return false;
        if (a.elemsize != 4u && !(a.elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage)))
            return false;
        if ((a.dims == 1 && a.h != 1) || (a.dims < 3 && a.c != 1) || (a.dims < 4 && a.d != 1))
            return false;
        if (a.w > INT_MAX / a.h / a.d || a.cstep > (size_t)INT_MAX)
            return false;

        // A view can end immediately after the last value, before its padding.
        const size_t plane = (size_t)a.w * a.h * a.d;
        if (a.c > 1 && (a.cstep < plane || a.cstep > (INT_MAX - plane) / (a.c - 1)))
            return false;
        return (a.c - 1) * a.cstep + plane <= a.alloc_bytes / a.elemsize;
    }

    static bool binaryop_overlaps(const CudaMat& a, const CudaMat& b)
    {
        const uintptr_t x = (uintptr_t)a.gpu_data;
        const uintptr_t y = (uintptr_t)b.gpu_data;
        return x <= y ? y - x < a.alloc_bytes : x - y < b.alloc_bytes;
    }

    // Match BinaryOp::forward without repacking the original device storage.
    static CudaMat binaryop_expand(const CudaMat& source, const CudaMat& other)
    {
        CudaMat view = source;
        view.dims = other.dims;
        if (source.dims == 1)
        {
            // A matching outer dimension takes precedence over width.
            if (source.w == (other.dims == 2 ? other.h : other.c))
            {
                view.w = 1;
                if (other.dims == 2)
                    view.h = source.w;
                else
                    view.c = source.w;
            }
        }
        else if (source.dims == 2)
        {
            view.w = 1;
            view.h = other.dims == 3 ? source.w : 1;
            view.d = other.dims == 4 ? source.w : 1;
            view.c = source.h;
        }
        else // 3D -> 4D
        {
            view.w = 1;
            view.h = source.w;
            view.d = source.h;
        }

        // New channels in a vector or matrix are contiguous. An existing
        // channel axis in a 3D tensor keeps its original padding.
        if (source.dims < 3)
            view.cstep = (size_t)view.w * view.h * view.d;
        return view;
    }

    static int binaryop_allocate(const CudaMat& a, const CudaMat& b, const CudaMat* existing, CudaMat& output, const Option& opt)
    {
        const int w = std::max(a.w, b.w);
        const int h = std::max(a.h, b.h);
        const int d = std::max(a.d, b.d);
        const int c = std::max(a.c, b.c);
        if (existing && existing->dims == a.dims && existing->w == w && existing->h == h && existing->d == d && existing->c == c
            && existing->elemsize == a.elemsize && existing->allocator == opt.blob_cudaallocator
            && existing->refcount && NCNN_XADD(existing->refcount, 0) == 1 && binaryop_valid_input(*existing, opt)
            && !binaryop_overlaps(*existing, a) && !binaryop_overlaps(*existing, b))
        {
            output = *existing;
            return 0;
        }

        if (a.dims == 1)
            output.create(w, a.elemsize, opt.blob_cudaallocator);
        else if (a.dims == 2)
            output.create(w, h, a.elemsize, opt.blob_cudaallocator);
        else if (a.dims == 3)
            output.create(w, h, c, a.elemsize, opt.blob_cudaallocator);
        else
            output.create(w, h, d, c, a.elemsize, opt.blob_cudaallocator);

        if (output.empty() || !output.gpu_data)
        {
            NCNN_LOGE("  *  CUDA BinaryOp forward failed  output allocation failed for w=%d,h=%d,d=%d,c=%d,dims=%d", w, h, d, c, a.dims);
            return -100;
        }
        return 0;
    }

    BinaryOp_cuda::BinaryOp_cuda()
    {
        one_blob_only = false;
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int BinaryOp_cuda::load_param(const ParamDict& pd)
    {
        op_type = pd.get(0, 0);
        with_scalar = pd.get(1, 0);
        b = pd.get(2, 0.f);

        one_blob_only = with_scalar != 0;
        support_cuda = binaryop_supported(op_type);
        support_inplace = support_cuda && one_blob_only;
#if NCNN_VALIDATION
        if (!support_cuda)
            return -1;
#endif // NCNN_VALIDATION
        return 0;
    }

    int BinaryOp_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA BinaryOp forward  op_type=%d with_scalar=%d b=%.4f", op_type, with_scalar, b);

        if (!binaryop_supported(op_type) || !with_scalar)
        {
            NCNN_LOGE("  *  CUDA BinaryOp forward failed  unsupported scalar operation op_type=%d", op_type);
            return -100;
        }
        if (!binaryop_valid_input(input_blob, opt))
        {
            NCNN_LOGE("  *  CUDA BinaryOp forward failed  invalid input shape, channel stride, allocation size or FP32/FP16/BF16 storage");
            return -100;
        }

        CudaMat output;
        const int alloc_ret = binaryop_allocate(input_blob, input_blob, &output_blob, output, opt);
        if (alloc_ret != 0)
            return alloc_ret;

        const int ret = binaryop_cuda(input_blob, b, output, op_type, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA BinaryOp forward failed  binaryop_cuda returned %d", ret);
            return ret;
        }
        output_blob = output;
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA BinaryOp forward done");
        return 0;
    }

    int BinaryOp_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
    {
        if (with_scalar && input_blobs.size() == 1)
        {
            output_blobs.resize(1);
            return forward(input_blobs[0], output_blobs[0], cmd, opt);
        }

        NCNN_LOGE("  *  Running CUDA BinaryOp forward  op_type=%d with_scalar=%d b=%.4f", op_type, with_scalar, b);

        if (!binaryop_supported(op_type) || with_scalar || input_blobs.size() != 2)
        {
            NCNN_LOGE("  *  CUDA BinaryOp forward failed  expected two inputs for a supported non-scalar operation");
            return -100;
        }

        const CudaMat& lhs = input_blobs[0];
        const CudaMat& rhs = input_blobs[1];
        if (!binaryop_valid_input(lhs, opt) || !binaryop_valid_input(rhs, opt) || lhs.elemsize != rhs.elemsize)
        {
            NCNN_LOGE("  *  CUDA BinaryOp forward failed  invalid input shape, channel stride, allocation size or mismatched FP32/FP16/BF16 storage");
            return -100;
        }

        CudaMat expanded;
        if (lhs.dims < rhs.dims)
            expanded = binaryop_expand(lhs, rhs);
        else if (rhs.dims < lhs.dims)
            expanded = binaryop_expand(rhs, lhs);

        const CudaMat& a = lhs.dims < rhs.dims ? expanded : lhs;
        const CudaMat& other = rhs.dims < lhs.dims ? expanded : rhs;
        CudaMat output;
        const int alloc_ret = binaryop_allocate(a, other, output_blobs.empty() ? nullptr : &output_blobs[0], output, opt);
        if (alloc_ret != 0)
            return alloc_ret;

        const int ret = binaryop_cuda(a, other, output, op_type, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA BinaryOp forward failed  binaryop_cuda returned %d", ret);
            return ret;
        }
        output_blobs.resize(1);
        output_blobs[0] = output;
        NCNN_LOGE("  *  forward output_blob[0] w=%d,h=%d,d=%d,c=%d,dims=%d", output_blobs[0].w, output_blobs[0].h, output_blobs[0].d, output_blobs[0].c, output_blobs[0].dims);
        NCNN_LOGE("  *  CUDA BinaryOp forward done");
        return 0;
    }

    int BinaryOp_cuda::forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA BinaryOp inplace  op_type=%d with_scalar=%d b=%.4f", op_type, with_scalar, b);

        if (!binaryop_supported(op_type) || !with_scalar)
        {
            NCNN_LOGE("  *  CUDA BinaryOp inplace failed  unsupported scalar operation op_type=%d", op_type);
            return -100;
        }

        if (!binaryop_valid_input(input_blob, opt))
        {
            NCNN_LOGE("  *  CUDA BinaryOp inplace failed  invalid input shape, channel stride, allocation size or FP32/FP16/BF16 storage");
            return -100;
        }

        const int ret = binaryop_cuda_inplace(input_blob, b, op_type, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA BinaryOp inplace failed  binaryop_cuda_inplace returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims);
        NCNN_LOGE("  *  CUDA BinaryOp inplace done");
        return 0;
    }

    int BinaryOp_cuda::forward_inplace(std::vector<CudaMat>& input_blobs, CudaCompute& cmd, const Option& opt) const
    {
        if (input_blobs.size() != 1)
        {
            NCNN_LOGE("  *  Running CUDA BinaryOp inplace  op_type=%d", op_type);
            NCNN_LOGE("  *  CUDA BinaryOp inplace failed  expected exactly one blob");
            return -100;
        }

        return forward_inplace(input_blobs[0], cmd, opt);
    }

} // namespace ncnn

#endif // NCNN_CUDA
