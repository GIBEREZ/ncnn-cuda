// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "maskedfill_cuda.h"

#if NCNN_CUDA

#include <limits.h>
#include <string.h>

namespace ncnn {

    static int maskedfill_error(const char* reason, int code = -1, const char* detail = "")
    {
#if NCNN_STDIO && defined(NDEBUG)
        fprintf(stderr, "  *  CUDA MaskedFill forward failed  %s%s\n", reason, detail);
#else
        NCNN_LOGE("  *  CUDA MaskedFill forward failed  %s%s", reason, detail);
#endif
        return code;
    }

    static bool maskedfill_valid_layout(const CudaMat& m)
    {
        if (!m.gpu_data || m.dims < 1 || m.dims > 4 || m.w <= 0 || m.h <= 0 || m.d <= 0 || m.c <= 0)
            return false;
        if ((m.dims == 1 && m.h != 1) || (m.dims < 3 && m.c != 1) || (m.dims < 4 && m.d != 1))
            return false;

        // CudaMat::total() and the device offsets must fit in an int.
        return m.elemsize && m.cstep <= (size_t)INT_MAX / m.c && m.cstep / m.d / m.h >= (size_t)m.w
               && (m.c - 1) * m.cstep + (size_t)m.w * m.h * m.d <= m.alloc_bytes / m.elemsize;
    }

    static int maskedfill_extent(int a, int b)
    {
        return a == 1 ? b : (b == 1 || a == b ? a : 0);
    }

    MaskedFill_cuda::MaskedFill_cuda()
        : value(0.f)
    {
        one_blob_only = false;
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_int8_storage = true;
    }

    int MaskedFill_cuda::load_param(const ParamDict& pd)
    {
        value = pd.get(0, 0.f);
        return 0;
    }

    int MaskedFill_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA MaskedFill forward  value=%g", value);

        if (input_blobs.size() != 2)
            return maskedfill_error("expected data and mask inputs");
        if (&input_blobs == &output_blobs)
            return maskedfill_error("input and output vectors must be distinct");
        if (output_blobs.size() != 1)
            return maskedfill_error("expected exactly one output slot");

        const CudaMat& data = input_blobs[0];
        const CudaMat& mask = input_blobs[1];
        if (!maskedfill_valid_layout(data))
            return maskedfill_error("empty data or invalid data layout");
        if (!maskedfill_valid_layout(mask))
            return maskedfill_error("empty mask or invalid mask layout");
        if (mask.elemsize != 1u && mask.elemsize != 2u && mask.elemsize != 4u)
            return maskedfill_error("expected byte, FP16, BF16 or FP32 mask");
        if ((data.elemsize == 2u || mask.elemsize == 2u) && !opt.use_fp16_storage && !opt.use_bf16_storage)
            return maskedfill_error("16-bit storage requires FP16 or BF16");

        unsigned int fill_bits;
        memcpy(&fill_bits, &value, sizeof(fill_bits));
        if (data.elemsize == 2u)
        {
            fill_bits = opt.use_bf16_storage ? float32_to_bfloat16(value) : float32_to_float16(value);
        }
        else if (data.elemsize == 1u)
        {
            // INT8 values are raw signed codes, with no implicit quantization.
            if (!opt.use_int8_storage || !opt.use_int8_inference)
                return maskedfill_error("INT8 data requires INT8 storage and inference");
            if ((fill_bits & 0x7f800000u) == 0x7f800000u || value < -128.f || value > 127.f || value != (int)value)
                return maskedfill_error("INT8 fill must be an integer in [-128, 127]");
            fill_bits = (unsigned char)(signed char)value;
        }
        else if (data.elemsize != 4u)
        {
            return maskedfill_error("expected FP32, FP16, BF16 or INT8 data");
        }

        // Right alignment maps a 3D channel to the depth axis of a 4D result.
        const int dims = data.dims > mask.dims ? data.dims : mask.dims;
        const int w = maskedfill_extent(data.w, mask.w);
        const int h = maskedfill_extent(data.h, mask.h);
        const int z = maskedfill_extent(data.dims == 3 ? data.c : data.d, mask.dims == 3 ? mask.c : mask.d);
        const int d = dims == 4 ? z : 1;
        const int c = dims == 4 ? maskedfill_extent(data.dims == 4 ? data.c : 1, mask.dims == 4 ? mask.c : 1) : z;
        if (!w || !h || !d || !c)
            return maskedfill_error("incompatible broadcast dimensions");

        CudaMat& output_blob = output_blobs[0];
        const bool reuse = output_blob.dims == dims && output_blob.w == w && output_blob.h == h
                           && output_blob.d == d && output_blob.c == c && output_blob.elemsize == data.elemsize
                           && output_blob.allocator == opt.blob_cudaallocator && maskedfill_valid_layout(output_blob)
                           && output_blob.gpu_data != data.gpu_data && output_blob.gpu_data != mask.gpu_data
                           && output_blob.refcount && NCNN_XADD(output_blob.refcount, 0) == 1;
        if (!reuse)
        {
            if (dims == 1)
                output_blob.create(w, data.elemsize, opt.blob_cudaallocator);
            else if (dims == 2)
                output_blob.create(w, h, data.elemsize, opt.blob_cudaallocator);
            else if (dims == 3)
                output_blob.create(w, h, c, data.elemsize, opt.blob_cudaallocator);
            else
                output_blob.create(w, h, d, c, data.elemsize, opt.blob_cudaallocator);

            if (output_blob.empty() || !output_blob.gpu_data)
                return maskedfill_error("output allocation failed", -100);
        }

        const int ret = maskedfill_cuda(data, mask, output_blob, fill_bits);
        if (ret != cudaSuccess)
            return maskedfill_error("kernel launch failed  ", -1, cudaGetErrorString(static_cast<cudaError_t>(ret)));

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA MaskedFill forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
