// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "tile_cuda.h"

#if NCNN_CUDA

#include <stdint.h>

namespace ncnn {

    static bool tile_output_shape_matches(const CudaMat& output_blob, int dims, int w, int h, int d, int c, size_t elemsize, CudaAllocator* allocator)
    {
        if (output_blob.dims != dims || output_blob.w != w || output_blob.elemsize != elemsize
            || output_blob.allocator != allocator || output_blob.gpu_data == 0)
            return false;

        const int top_h = dims >= 2 ? h : 1;
        const int top_d = dims >= 4 ? d : 1;
        const int top_c = dims >= 3 ? c : 1;
        if (output_blob.h != top_h || output_blob.d != top_d || output_blob.c != top_c)
            return false;

        const size_t logical_plane = (size_t)w * top_h * top_d;
        if (output_blob.cstep < logical_plane)
            return false;

        const size_t required_bytes = output_blob.cstep * top_c * elemsize;
        return output_blob.alloc_bytes >= required_bytes;
    }

    static int tile_create_output(CudaMat& output_blob, int dims, int w, int h, int d, int c, size_t elemsize, CudaAllocator* allocator)
    {
        output_blob.release();

        if (dims == 1)
            output_blob.create(w, elemsize, allocator);
        else if (dims == 2)
            output_blob.create(w, h, elemsize, allocator);
        else if (dims == 3)
            output_blob.create(w, h, c, elemsize, allocator);
        else if (dims == 4)
            output_blob.create(w, h, d, c, elemsize, allocator);
        else
            return -1;

        return output_blob.empty() ? -100 : 0;
    }

    static bool tile_mul_overflow_int(int a, int b, int& result)
    {
        const int64_t value = (int64_t)a * b;
        if (value <= 0 || value > INT32_MAX)
            return true;

        result = (int)value;
        return false;
    }

    Tile_cuda::Tile_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_int8_storage = true;
    }

    int Tile_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        if (input_blob.empty() || input_blob.gpu_data == 0)
        {
            NCNN_LOGE("  *  CUDA Tile forward failed  input is empty");
            return -1;
        }
        if (input_blob.elemsize != sizeof(float) && input_blob.elemsize != 1u
            && !(input_blob.elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage)))
        {
            NCNN_LOGE("  *  CUDA Tile forward failed  expected FP32, INT8 or enabled FP16/BF16 pack1 input");
            return -1;
        }
        if (input_blob.dims < 1 || input_blob.dims > 4)
        {
            NCNN_LOGE("  *  CUDA Tile forward failed  unsupported dims=%d", input_blob.dims);
            return -1;
        }

        int repeat_w = 1;
        int repeat_h = 1;
        int repeat_d = 1;
        int repeat_c = 1;

        const int repeats_num = repeats.w;
        if (repeats_num < 0 || repeats_num > 4)
        {
            NCNN_LOGE("  *  CUDA Tile forward failed  unsupported repeats length=%d", repeats_num);
            return -1;
        }

        if (repeats.empty())
        {
            if (tiles <= 0)
            {
                NCNN_LOGE("  *  CUDA Tile forward failed  invalid tiles=%d", tiles);
                return -1;
            }

            if (input_blob.dims == 1)
                repeat_w = tiles;
            else if (input_blob.dims == 2)
            {
                if (axis == 0)
                    repeat_h = tiles;
                if (axis == 1)
                    repeat_w = tiles;
            }
            else if (input_blob.dims == 3)
            {
                if (axis == 0)
                    repeat_c = tiles;
                if (axis == 1)
                    repeat_h = tiles;
                if (axis == 2)
                    repeat_w = tiles;
            }
            else
            {
                if (axis == 0)
                    repeat_c = tiles;
                if (axis == 1)
                    repeat_d = tiles;
                if (axis == 2)
                    repeat_h = tiles;
                if (axis == 3)
                    repeat_w = tiles;
            }
        }
        else
        {
            const int* repeats_ptr = repeats;

            if (repeats_num == 1)
            {
                repeat_w = repeats_ptr[0];
            }
            else if (repeats_num == 2)
            {
                repeat_h = repeats_ptr[0];
                repeat_w = repeats_ptr[1];
            }
            else if (repeats_num == 3)
            {
                if (input_blob.dims == 4)
                {
                    repeat_d = repeats_ptr[0];
                    repeat_h = repeats_ptr[1];
                    repeat_w = repeats_ptr[2];
                }
                else
                {
                    repeat_c = repeats_ptr[0];
                    repeat_h = repeats_ptr[1];
                    repeat_w = repeats_ptr[2];
                }
            }
            else
            {
                repeat_c = repeats_ptr[0];
                repeat_d = repeats_ptr[1];
                repeat_h = repeats_ptr[2];
                repeat_w = repeats_ptr[3];
            }
        }

        if (repeat_w <= 0 || repeat_h <= 0 || repeat_d <= 0 || repeat_c <= 0)
        {
            NCNN_LOGE("  *  CUDA Tile forward failed  repeats must be positive");
            return -1;
        }

        NCNN_LOGE("  *  Running CUDA Tile forward  dims=%d axis=%d tiles=%d repeats=%d repeat_w=%d repeat_h=%d repeat_d=%d repeat_c=%d",
                  input_blob.dims, axis, tiles, repeats_num, repeat_w, repeat_h, repeat_d, repeat_c);

        const int outdims = repeats_num > input_blob.dims ? repeats_num : input_blob.dims;
        if (repeat_w == 1 && repeat_h == 1 && repeat_d == 1 && repeat_c == 1
            && (repeats_num == 0 || input_blob.dims == repeats_num))
        {
            output_blob = input_blob;
            NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d",
                      output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
            NCNN_LOGE("  *  CUDA Tile forward done");
            return 0;
        }

        int outw = 0;
        int outh = 0;
        int outd = 0;
        int outc = 0;
        if (tile_mul_overflow_int(input_blob.w, repeat_w, outw)
            || tile_mul_overflow_int(input_blob.h, repeat_h, outh)
            || tile_mul_overflow_int(input_blob.d, repeat_d, outd)
            || tile_mul_overflow_int(input_blob.c, repeat_c, outc))
        {
            NCNN_LOGE("  *  CUDA Tile forward failed  output shape overflows int");
            return -1;
        }

        const bool reuse_top = tile_output_shape_matches(output_blob, outdims, outw, outh, outd, outc, input_blob.elemsize, opt.blob_cudaallocator)
                               && output_blob.gpu_data != input_blob.gpu_data;
        if (!reuse_top)
        {
            const int ret = tile_create_output(output_blob, outdims, outw, outh, outd, outc, input_blob.elemsize, opt.blob_cudaallocator);
            if (ret != 0)
            {
                NCNN_LOGE("  *  CUDA Tile forward failed  output allocation failed");
                return ret;
            }
        }

        const int ret = tile_cuda(input_blob, output_blob, repeat_w, repeat_h, repeat_d, repeat_c, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Tile forward failed  tile_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d",
                  output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Tile forward done");

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
