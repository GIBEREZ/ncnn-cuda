// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "tile_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime_api.h>

#include <stdint.h>

#ifndef NCNN_TILE_CUDA_DEBUG
#define NCNN_TILE_CUDA_DEBUG 0
#endif

namespace ncnn {

static bool tile_output_shape_matches(const CudaMat& top_blob, int dims, int w, int h, int d, int c)
{
    if (top_blob.dims != dims || top_blob.w != w || top_blob.elemsize != sizeof(float) || top_blob.gpu_data == 0)
        return false;

    const int top_h = dims >= 2 ? h : 1;
    const int top_d = dims >= 4 ? d : 1;
    const int top_c = dims >= 3 ? c : 1;
    if (top_blob.h != top_h || top_blob.d != top_d || top_blob.c != top_c)
        return false;

    const size_t logical_plane = (size_t)w * top_h * top_d;
    if (top_blob.cstep < logical_plane)
        return false;

    const size_t required_bytes = top_blob.cstep * top_c * sizeof(float);
    return top_blob.alloc_bytes >= required_bytes;
}

static int tile_create_output(CudaMat& top_blob, int dims, int w, int h, int d, int c)
{
    top_blob.release();

    if (dims == 1)
        top_blob.create(w, sizeof(float));
    else if (dims == 2)
        top_blob.create(w, h, sizeof(float));
    else if (dims == 3)
        top_blob.create(w, h, c, sizeof(float));
    else if (dims == 4)
        top_blob.create(w, h, d, c, sizeof(float));
    else
        return -1;

    return top_blob.empty() ? -100 : 0;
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
}

int Tile_cuda::forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& /*opt*/) const
{
    if (bottom_blob.empty() || bottom_blob.gpu_data == 0)
    {
        NCNN_LOGE("  *  CUDA Tile forward error: input is empty");
        return -1;
    }
    if (bottom_blob.elemsize != sizeof(float))
    {
        NCNN_LOGE("  *  CUDA Tile forward error: only FP32 input is supported");
        return -1;
    }
    if (bottom_blob.dims < 1 || bottom_blob.dims > 4)
    {
        NCNN_LOGE("  *  CUDA Tile forward error: unsupported dims=%d", bottom_blob.dims);
        return -1;
    }

    int repeat_w = 1;
    int repeat_h = 1;
    int repeat_d = 1;
    int repeat_c = 1;

    const int repeats_num = repeats.w;
    if (repeats_num < 0 || repeats_num > 4)
    {
        NCNN_LOGE("  *  CUDA Tile forward error: unsupported repeats length=%d", repeats_num);
        return -1;
    }

    if (repeats.empty())
    {
        if (tiles <= 0)
        {
            NCNN_LOGE("  *  CUDA Tile forward error: invalid tiles=%d", tiles);
            return -1;
        }

        if (bottom_blob.dims == 1)
            repeat_w = tiles;
        else if (bottom_blob.dims == 2)
        {
            if (axis == 0) repeat_h = tiles;
            if (axis == 1) repeat_w = tiles;
        }
        else if (bottom_blob.dims == 3)
        {
            if (axis == 0) repeat_c = tiles;
            if (axis == 1) repeat_h = tiles;
            if (axis == 2) repeat_w = tiles;
        }
        else
        {
            if (axis == 0) repeat_c = tiles;
            if (axis == 1) repeat_d = tiles;
            if (axis == 2) repeat_h = tiles;
            if (axis == 3) repeat_w = tiles;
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
            if (bottom_blob.dims == 4)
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
        NCNN_LOGE("  *  CUDA Tile forward error: repeats must be positive");
        return -1;
    }

    const int outdims = repeats_num > bottom_blob.dims ? repeats_num : bottom_blob.dims;
    if (repeat_w == 1 && repeat_h == 1 && repeat_d == 1 && repeat_c == 1
        && (repeats_num == 0 || bottom_blob.dims == repeats_num))
    {
        top_blob = bottom_blob;
#if NCNN_TILE_CUDA_DEBUG
        NCNN_LOGE("  *  forward output_blob[0] w=%d,h=%d,d=%d,c=%d,dims=%d",
                  top_blob.w, top_blob.h, top_blob.d, top_blob.c, top_blob.dims);
        NCNN_LOGE("  *  CUDA Tile forward done");
#endif
        return 0;
    }

    int outw = 0;
    int outh = 0;
    int outd = 0;
    int outc = 0;
    if (tile_mul_overflow_int(bottom_blob.w, repeat_w, outw)
        || tile_mul_overflow_int(bottom_blob.h, repeat_h, outh)
        || tile_mul_overflow_int(bottom_blob.d, repeat_d, outd)
        || tile_mul_overflow_int(bottom_blob.c, repeat_c, outc))
    {
        NCNN_LOGE("  *  CUDA Tile forward error: output shape overflows int");
        return -1;
    }

#if NCNN_TILE_CUDA_DEBUG
    NCNN_LOGE("  *  Running CUDA Tile forward  dims=%d axis=%d tiles=%d repeats=%d repeat_w=%d repeat_h=%d repeat_d=%d repeat_c=%d",
              bottom_blob.dims, axis, tiles, repeats_num, repeat_w, repeat_h, repeat_d, repeat_c);
#endif

    const bool reuse_top = tile_output_shape_matches(top_blob, outdims, outw, outh, outd, outc)
                           && top_blob.gpu_data != bottom_blob.gpu_data;
    if (!reuse_top)
    {
        const int ret = tile_create_output(top_blob, outdims, outw, outh, outd, outc);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Tile forward error: output allocation failed");
            return ret;
        }
    }

    if (tile_cuda(bottom_blob, top_blob, repeat_w, repeat_h, repeat_d, repeat_c) != 0)
    {
        NCNN_LOGE("  *  CUDA Tile forward error: CUDA copy failed");
        return -1;
    }

#if NCNN_TILE_CUDA_DEBUG
    NCNN_LOGE("  *  forward output_blob[0] w=%d,h=%d,d=%d,c=%d,dims=%d",
              top_blob.w, top_blob.h, top_blob.d, top_blob.c, top_blob.dims);
    NCNN_LOGE("  *  CUDA Tile forward done");
#endif

    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
