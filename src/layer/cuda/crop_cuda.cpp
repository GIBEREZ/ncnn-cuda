// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "crop_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime_api.h>

#ifndef NCNN_CROP_CUDA_DEBUG
#define NCNN_CROP_CUDA_DEBUG 0
#endif

namespace ncnn {

    static Mat cuda_mat_shape(const CudaMat& m)
    {
        if (m.dims == 1)
            return Mat(m.w, (void*)0, 4u);
        if (m.dims == 2)
            return Mat(m.w, m.h, (void*)0, 4u);
        if (m.dims == 3)
            return Mat(m.w, m.h, m.c, (void*)0, 4u);
        if (m.dims == 4)
            return Mat(m.w, m.h, m.d, m.c, (void*)0, 4u);

        return Mat();
    }

    static int copy_reference_crop_params(const CudaMat& reference_blob, int required, int* param_data)
    {
        if (reference_blob.gpu_data == 0 || reference_blob.elemsize != sizeof(int) || (size_t)reference_blob.w * reference_blob.h * reference_blob.d < (size_t)required)
            return -1;

        if (cudaMemcpyAsync(param_data, reference_blob.gpu_data, (size_t)required * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess)
            return -1;
        if (cudaStreamSynchronize(0) != cudaSuccess)
            return -1;

        return 0;
    }

    static bool supported_crop_storage(const CudaMat& input, const Option& opt)
    {
        // Crop copies payload bits and never performs floating-point arithmetic.
        return input.elemsize == 4u || input.elemsize == 1u
               || (input.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage));
    }

    Crop_cuda::Crop_cuda()
    {
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_int8_storage = true;
    }

    int Crop_cuda::forward_crop(const CudaMat& input_blob, CudaMat& output_blob, int woffset, int hoffset, int doffset, int coffset, int outw, int outh, int outd, int outc, CudaAllocator* allocator) const
    {
        const int dims = input_blob.dims;

        if (woffset < 0 || hoffset < 0 || doffset < 0 || coffset < 0)
        {
            NCNN_CROP_CUDA_LOG_ERROR("  *  CUDA Crop forward failed  negative crop offset");
            return -1;
        }
        if (outw <= 0 || outh <= 0 || outd <= 0 || outc <= 0
            || outw > input_blob.w - woffset
            || outh > input_blob.h - hoffset
            || outd > input_blob.d - doffset
            || outc > input_blob.c - coffset)
        {
            NCNN_CROP_CUDA_LOG_ERROR("  *  CUDA Crop forward failed  invalid crop bounds");
            return -1;
        }

        if (outw == input_blob.w && outh == input_blob.h && outd == input_blob.d && outc == input_blob.c)
        {
            output_blob = input_blob;
            return 0;
        }

        if (&input_blob == &output_blob)
        {
            NCNN_CROP_CUDA_LOG_ERROR("  *  CUDA Crop forward failed  crop requires a distinct output");
            return -1;
        }

        const bool reuse_top = output_blob.dims == dims
                               && output_blob.w == outw
                               && output_blob.h == outh
                               && output_blob.d == outd
                               && output_blob.c == outc
                               && output_blob.elemsize == input_blob.elemsize
                               && output_blob.allocator == allocator
                               && output_blob.gpu_data != 0
                               && output_blob.gpu_data != input_blob.gpu_data
                               && output_blob.refcount && NCNN_XADD(output_blob.refcount, 0) == 1;
        if (!reuse_top)
        {
            if (dims == 1)
                output_blob.create(outw, input_blob.elemsize, allocator);
            else if (dims == 2)
                output_blob.create(outw, outh, input_blob.elemsize, allocator);
            else if (dims == 3)
                output_blob.create(outw, outh, outc, input_blob.elemsize, allocator);
            else
                output_blob.create(outw, outh, outd, outc, input_blob.elemsize, allocator);

            if (output_blob.empty())
            {
                NCNN_CROP_CUDA_LOG_ERROR("  *  CUDA Crop forward failed  output allocation failed");
                return -100;
            }
        }

        return crop_cuda(input_blob, output_blob, woffset, hoffset, doffset, coffset);
    }

    int Crop_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const
    {
        if (input_blob.empty())
        {
            NCNN_CROP_CUDA_LOG_ERROR("  *  CUDA Crop forward failed  input is empty");
            return -1;
        }
        if (!supported_crop_storage(input_blob, opt))
        {
            NCNN_CROP_CUDA_LOG_ERROR("  *  CUDA Crop forward failed  unsupported input storage");
            return -1;
        }

        int _woffset = 0;
        int _hoffset = 0;
        int _doffset = 0;
        int _coffset = 0;
        int _outw = input_blob.w;
        int _outh = input_blob.h;
        int _outd = input_blob.d;
        int _outc = input_blob.c;

        if (!starts_expr.empty() && !ends_expr.empty())
        {
            std::vector<Mat> bottom_shapes(1);
            bottom_shapes[0] = cuda_mat_shape(input_blob);
            if (eval_crop_expr(bottom_shapes, _woffset, _hoffset, _doffset, _coffset, _outw, _outh, _outd, _outc) != 0)
            {
                NCNN_CROP_CUDA_LOG_ERROR("  *  CUDA Crop forward failed  cannot evaluate crop expression");
                return -1;
            }
        }
        else
        {
            resolve_crop_roi(cuda_mat_shape(input_blob), _woffset, _hoffset, _doffset, _coffset, _outw, _outh, _outd, _outc);
        }

#if NCNN_CROP_CUDA_DEBUG
        NCNN_LOGE("  *  Running CUDA Crop forward  dims=%d woffset=%d hoffset=%d doffset=%d coffset=%d outw=%d outh=%d outd=%d outc=%d",
                  input_blob.dims, _woffset, _hoffset, _doffset, _coffset, _outw, _outh, _outd, _outc);
#endif

        const int ret = forward_crop(input_blob, output_blob, _woffset, _hoffset, _doffset, _coffset, _outw, _outh, _outd, _outc, opt.blob_cudaallocator);
        if (ret != 0)
            return ret;

#if NCNN_CROP_CUDA_DEBUG
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Crop forward done");
#endif

        return 0;
    }

    int Crop_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const
    {
        if (input_blobs.empty() || input_blobs[0].empty())
        {
            NCNN_CROP_CUDA_LOG_ERROR("  *  CUDA Crop forward failed  input is empty");
            return -1;
        }
        if (output_blobs.empty())
        {
            NCNN_CROP_CUDA_LOG_ERROR("  *  CUDA Crop forward failed  output blob is missing");
            return -1;
        }
        if (!supported_crop_storage(input_blobs[0], opt))
        {
            NCNN_CROP_CUDA_LOG_ERROR("  *  CUDA Crop forward failed  unsupported input storage");
            return -1;
        }

        const CudaMat& input_blob = input_blobs[0];
        CudaMat& output_blob = output_blobs[0];

        int _woffset = 0;
        int _hoffset = 0;
        int _doffset = 0;
        int _coffset = 0;
        int _outw = input_blob.w;
        int _outh = input_blob.h;
        int _outd = input_blob.d;
        int _outc = input_blob.c;

        if (!starts_expr.empty() && !ends_expr.empty())
        {
            std::vector<Mat> bottom_shapes(input_blobs.size());
            for (size_t i = 0; i < input_blobs.size(); i++)
                bottom_shapes[i] = cuda_mat_shape(input_blobs[i]);

            if (eval_crop_expr(bottom_shapes, _woffset, _hoffset, _doffset, _coffset, _outw, _outh, _outd, _outc) != 0)
            {
                NCNN_CROP_CUDA_LOG_ERROR("  *  CUDA Crop forward failed  cannot evaluate crop expression");
                return -1;
            }
        }
        else if (this->woffset == -233)
        {
            if (input_blobs.size() < 2)
            {
                NCNN_CROP_CUDA_LOG_ERROR("  *  CUDA Crop forward failed  crop parameter blob is missing");
                return -1;
            }

            const int required_params = input_blob.dims == 1 ? 4 : input_blob.dims == 2 ? 5
                                                               : input_blob.dims == 3   ? 6
                                                                                        : 8;
            int crop_params[8];
            if (copy_reference_crop_params(input_blobs[1], required_params, crop_params) != 0)
            {
                NCNN_CROP_CUDA_LOG_ERROR("  *  CUDA Crop forward failed  cannot read crop parameter blob");
                return -1;
            }

            resolve_crop_roi(cuda_mat_shape(input_blob), crop_params, _woffset, _hoffset, _doffset, _coffset, _outw, _outh, _outd, _outc);
        }
        else
        {
            if (input_blobs.size() < 2)
            {
                NCNN_CROP_CUDA_LOG_ERROR("  *  CUDA Crop forward failed  reference blob is missing");
                return -1;
            }

            resolve_crop_roi(cuda_mat_shape(input_blob), cuda_mat_shape(input_blobs[1]), _woffset, _hoffset, _doffset, _coffset, _outw, _outh, _outd, _outc);
        }

#if NCNN_CROP_CUDA_DEBUG
        NCNN_LOGE("  *  Running CUDA Crop forward  dims=%d woffset=%d hoffset=%d doffset=%d coffset=%d outw=%d outh=%d outd=%d outc=%d",
                  input_blob.dims, _woffset, _hoffset, _doffset, _coffset, _outw, _outh, _outd, _outc);
#endif

        const int ret = forward_crop(input_blob, output_blob, _woffset, _hoffset, _doffset, _coffset, _outw, _outh, _outd, _outc, opt.blob_cudaallocator);
        if (ret != 0)
            return ret;

#if NCNN_CROP_CUDA_DEBUG
        NCNN_LOGE("  *  forward output_blob[0] w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Crop forward done");
#endif

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
