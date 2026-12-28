// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctrescalehu_cuda.h"

#if NCNN_CUDA

#include "allocator.h"
#include "command.h"
#include <climits>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace ncnn {

    static int ctrescalehu_forward_error(const char* reason, int code = -1)
    {
        NCNN_LOGE("  *  CUDA CTRescaleHU forward failed  %s", reason);
        return code;
    }

    static int ctrescalehu_finish_forward(int ret, const CudaMat& output_blob)
    {
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTRescaleHU forward failed  ctrescalehu_cuda returned %d", ret);
            return ret;
        }
        if (output_blob.empty())
            return ctrescalehu_forward_error("missing output", -100);

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA CTRescaleHU forward done");
        return 0;
    }

    static bool ctrescalehu_aligned(const CudaMat& blob, size_t alignment)
    {
        // Full CudaMat allocations from CUDA and the built-in pools are already aligned.
        if (blob.refcount && (!blob.allocator || blob.allocator->type != CudaAllocator::Custom))
            return true;
        return reinterpret_cast<std::uintptr_t>(blob.gpu_data) % alignment == 0;
    }

    static int ctrescalehu_check_output(const CudaMat& output)
    {
        if (output.empty())
            return ctrescalehu_forward_error("output allocation failed", -100);
        if (!ctrescalehu_aligned(output, alignof(float)))
            return ctrescalehu_forward_error("misaligned output from custom allocator");
        return 0;
    }

    static int ctrescalehu_validate_inputs(const CudaMat* inputs, size_t count, const CudaMat& output,
        size_t elemsize, CudaCompute& cmd, const Option& opt, CudaAllocator*& allocator)
    {
        if (!opt.use_cuda)
            return ctrescalehu_forward_error("CUDA is disabled");

        int device = -1;
        const cudaError_t status = cudaGetDevice(&device);
        if (status != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTRescaleHU forward failed  cudaGetDevice  %s", cudaGetErrorString(status));
            return -2;
        }
        for (size_t i = 0; i < count; ++i)
        {
            const CudaMat& m = inputs[i];
            if (&m == &output)
                return ctrescalehu_forward_error("inplace execution is not supported");
            if (m.empty() || m.elemsize != elemsize || m.dims < 1 || m.dims > 4 ||
                m.w <= 0 || m.h <= 0 || m.d <= 0 || m.c <= 0 || (m.dims < 4 && m.d != 1) ||
                (m.dims < 3 && m.c != 1) || (m.dims == 1 && m.h != 1) ||
                m.cstep > (size_t)INT_MAX / m.c || m.cstep > m.alloc_bytes / elemsize / m.c ||
                (size_t)m.w * m.h > m.cstep / m.d)
            {
                NCNN_LOGE("  *  CUDA CTRescaleHU forward failed  input_blob[%zu] has invalid shape, stride or storage, expected %zu-byte elements", i, elemsize);
                return -1;
            }

            if (!ctrescalehu_aligned(m, elemsize))
            {
                NCNN_LOGE("  *  CUDA CTRescaleHU forward failed  input_blob[%zu] requires %zu-byte alignment", i, elemsize);
                return -1;
            }

            cudaPointerAttributes attr{};
            const cudaError_t err = cudaPointerGetAttributes(&attr, m.gpu_data);
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA CTRescaleHU forward failed  cudaPointerGetAttributes for input_blob[%zu]  %s", i, cudaGetErrorString(err));
                return -2;
            }
            if (attr.type != cudaMemoryTypeDevice || attr.device != device)
                return ctrescalehu_forward_error("input is not in device memory on the current GPU");
        }

        allocator = opt.blob_cudaallocator;
        if (!allocator && opt.use_local_pool_allocator)
        {
            allocator = cmd.blob_allocator();
            if (!allocator)
                return ctrescalehu_forward_error("command blob allocator unavailable", -100);
        }
        return 0;
    }

    CTRescaleHU_cuda::CTRescaleHU_cuda()
    {
        one_blob_only = true;
        support_inplace = false;
        support_cuda = true;
    }

    int CTRescaleHU_cuda::load_param(const ParamDict& pd)
    {
        if (!pd.type(0) || pd.type(0) > 3 || !pd.type(1) || pd.type(1) > 3 || pd.get(29, 0) != 0)
            return -1;
        slope = pd.get(0, 0.f);
        intercept = pd.get(1, 0.f);
        return slope != 0.f && std::isfinite(intercept) && std::isfinite(4095.f * slope + intercept) ? 0 : -1;
    }

    int CTRescaleHU_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA CTRescaleHU forward  slope=%.4f intercept=%.4f", slope, intercept);
        if (slope == 0.f || input_blob.dims != 4 || input_blob.c != 1)
            return ctrescalehu_forward_error("expected nonzero slope and a single-channel 4D raw volume");

        // Preserve unsigned container bits. The input is not FP16 or BF16.
        CudaAllocator* allocator = nullptr;
        const int status = ctrescalehu_validate_inputs(&input_blob, 1, output_blob, sizeof(uint16_t), cmd, opt, allocator);
        if (status != 0)
            return status;

        output_blob.create(input_blob.w, input_blob.h, input_blob.d, 1, sizeof(float), allocator);
        const int output_status = ctrescalehu_check_output(output_blob);
        if (output_status != 0)
            return output_status;

        const int ret = ctrescalehu_cuda(input_blob, output_blob, slope, intercept, cmd, opt);
        return ctrescalehu_finish_forward(ret, output_blob);
    }

} // namespace ncnn

#endif // NCNN_CUDA
