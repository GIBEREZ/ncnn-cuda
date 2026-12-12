// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "padding_cuda.h"

#if NCNN_CUDA
#include <cuda_runtime_api.h>
#include <limits.h>

#if NCNN_STDIO && defined(NDEBUG)
#define NCNN_PADDING_CUDA_LOG_ERROR(...) \
    do                                   \
    {                                    \
        fprintf(stderr, __VA_ARGS__);    \
        fputc('\n', stderr);             \
    } while (0)
#else
#define NCNN_PADDING_CUDA_LOG_ERROR(...) NCNN_LOGE(__VA_ARGS__)
#endif

#ifndef NCNN_PADDING_CUDA_DEBUG
#define NCNN_PADDING_CUDA_DEBUG 0
#endif

namespace ncnn {

    static int padded_extent(int size, int before, int after)
    {
        const long long extent = (long long)size + before + after;
        if (extent <= 0 || extent > INT_MAX || (long long)size + after - 1 > INT_MAX)
            return 0;
        return (int)extent;
    }

    Padding_cuda::Padding_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_int8_storage = true;
    }

    int Padding_cuda::load_model(const ModelBin& mb)
    {
        per_channel_values.release();
        per_channel_fp16.release();
        per_channel_bf16.release();
        const int ret = Padding::load_model(mb);
        if (ret != 0 || !per_channel_pad_data_size)
            return ret;

        if (per_channel_pad_data.empty() || per_channel_pad_data.elemsize != sizeof(float)
            || per_channel_pad_data.w < per_channel_pad_data_size)
        {
            NCNN_PADDING_CUDA_LOG_ERROR("  *  CUDA Padding load_model error: invalid per-channel values");
            return -100;
        }

        // Use the CPU scalar encoders, including their handling of ties and subnormals.
        Mat fp16(per_channel_pad_data_size, (size_t)2u);
        Mat bf16(per_channel_pad_data_size, (size_t)2u);
        if (fp16.empty() || bf16.empty())
        {
            NCNN_PADDING_CUDA_LOG_ERROR("  *  CUDA Padding load_model error: could not allocate converted values");
            return -100;
        }
        for (int q = 0; q < per_channel_pad_data_size; q++)
        {
            ((unsigned short*)fp16)[q] = float32_to_float16(per_channel_pad_data[q]);
            ((unsigned short*)bf16)[q] = float32_to_bfloat16(per_channel_pad_data[q]);
        }
        // Model data may be a view without trailing alignment bytes.
        CudaMat raw(per_channel_pad_data.range(0, per_channel_pad_data_size));
        CudaMat half_values(fp16), brain_values(bf16);
        if (raw.empty() || half_values.empty() || brain_values.empty())
        {
            NCNN_PADDING_CUDA_LOG_ERROR("  *  CUDA Padding load_model error: could not upload per-channel values");
            return -100;
        }
        per_channel_values = raw;
        per_channel_fp16 = half_values;
        per_channel_bf16 = brain_values;
        return 0;
    }

    int Padding_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const
    {
#if NCNN_PADDING_CUDA_DEBUG
        NCNN_LOGE("  *  Running CUDA Padding forward  top=%d bottom=%d left=%d right=%d front=%d behind=%d type=%d value=%g per_channel=%d",
                  top, bottom, left, right, front, behind, type, value, per_channel_pad_data_size);
#endif
        if (input_blob.empty() || !input_blob.gpu_data)
        {
            NCNN_PADDING_CUDA_LOG_ERROR("  *  CUDA Padding forward failed  empty input");
            return -1;
        }

        const int dims = input_blob.dims;
        const size_t elemsize = input_blob.elemsize;
        const bool use_16bit = elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage);
        if (dims < 1 || dims > 4 || (elemsize != sizeof(float) && elemsize != sizeof(signed char) && !use_16bit))
        {
            NCNN_PADDING_CUDA_LOG_ERROR("  *  CUDA Padding forward failed  unsupported input dims=%d elemsize=%zu", dims, elemsize);
            return -1;
        }

        if (top == 0 && bottom == 0 && left == 0 && right == 0 && front == 0 && behind == 0)
        {
            output_blob = input_blob;
        }
        else
        {
            if (&input_blob == &output_blob)
            {
                NCNN_PADDING_CUDA_LOG_ERROR("  *  CUDA Padding forward failed  input and output are the same tensor");
                return -1;
            }

            const int outw = padded_extent(input_blob.w, left, right);
            const int outh = dims >= 2 ? padded_extent(input_blob.h, top, bottom) : 1;
            const int outd = dims == 4 ? padded_extent(input_blob.d, front, behind) : 1;
            const int outc = dims == 3 ? padded_extent(input_blob.c, front, behind) : input_blob.c;
            if (!outw || !outh || !outd || !outc)
            {
                NCNN_PADDING_CUDA_LOG_ERROR("  *  CUDA Padding forward failed  invalid output shape");
                return -100;
            }

            if (type < 0 || type > 2
                || (type == 2 && (left >= input_blob.w || right >= input_blob.w || (dims >= 2 && (top >= input_blob.h || bottom >= input_blob.h)) || (dims == 3 && (front >= input_blob.c || behind >= input_blob.c)) || (dims == 4 && (front >= input_blob.d || behind >= input_blob.d)))))
            {
                NCNN_PADDING_CUDA_LOG_ERROR("  *  CUDA Padding forward failed  invalid border type or reflection extent");
                return -1;
            }

            const void* pad_values = 0;
            if (type == 0 && dims >= 3 && per_channel_pad_data_size)
            {
                const CudaMat& values = use_16bit ? (opt.use_bf16_storage ? per_channel_bf16 : per_channel_fp16) : per_channel_values;
                if (values.empty() || values.w < outc)
                {
                    NCNN_PADDING_CUDA_LOG_ERROR("  *  CUDA Padding forward failed  insufficient per-channel values");
                    return -1;
                }
                pad_values = values.gpu_data;
            }

            // Keep shallow copies of earlier outputs intact.
            const bool reuse_output = output_blob.dims == dims && output_blob.w == outw && output_blob.h == outh
                                      && output_blob.d == outd && output_blob.c == outc && output_blob.elemsize == elemsize
                                      && output_blob.allocator == opt.blob_cudaallocator && output_blob.gpu_data && output_blob.gpu_data != input_blob.gpu_data
                                      && output_blob.refcount && NCNN_XADD(output_blob.refcount, 0) == 1;
            if (!reuse_output)
            {
                if (dims == 1)
                    output_blob.create(outw, elemsize, opt.blob_cudaallocator);
                else if (dims == 2)
                    output_blob.create(outw, outh, elemsize, opt.blob_cudaallocator);
                else if (dims == 3)
                    output_blob.create(outw, outh, outc, elemsize, opt.blob_cudaallocator);
                else
                    output_blob.create(outw, outh, outd, outc, elemsize, opt.blob_cudaallocator);

                if (output_blob.empty() || !output_blob.gpu_data)
                {
                    NCNN_PADDING_CUDA_LOG_ERROR("  *  CUDA Padding forward failed  output allocation failed");
                    return -100;
                }
            }

            const unsigned short value16 = use_16bit && type == 0
                                               ? (opt.use_bf16_storage ? float32_to_bfloat16(value) : float32_to_float16(value))
                                               : 0;
            const int result = padding_cuda(input_blob, output_blob, left, dims >= 2 ? top : 0, dims >= 3 ? front : 0,
                                            type, value, value16, pad_values);
            if (result != cudaSuccess)
            {
                NCNN_PADDING_CUDA_LOG_ERROR("  *  CUDA Padding forward failed  CUDA launch failed: %s", cudaGetErrorString(static_cast<cudaError_t>(result)));
                return -1;
            }
        }

#if NCNN_PADDING_CUDA_DEBUG
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d",
                  output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Padding forward done");
#endif
        return 0;
    }

} // namespace ncnn
#endif // NCNN_CUDA
