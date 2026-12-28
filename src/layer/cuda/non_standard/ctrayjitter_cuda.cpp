// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctrayjitter_cuda.h"

#if NCNN_CUDA

#include "allocator.h"
#include "command.h"
#include <climits>
#include <cstdint>
#include <cuda_runtime.h>

namespace ncnn {

    static bool ctrayjitter_param_bool(const ParamDict& pd, int id, bool& value)
    {
        const int flag = pd.get(id, pd.type(id) ? -1 : 0);
        if (flag != 0 && flag != 1)
            return false;
        value = flag != 0;
        return true;
    }

    // ncnn reserves 30 and 31. With 29=1 the last input holds per-call parameters.
    static bool ctrayjitter_dynamic_param(const ParamDict& pd, bool& enabled)
    {
        return ctrayjitter_param_bool(pd, 29, enabled);
    }

    // The host validates the shape while the parameter values stay on device.
    static bool ctrayjitter_param_shape(const CudaMat& blob, int count)
    {
        return count > 0 && blob.dims == 1 && blob.w == count;
    }

    static const float* ctrayjitter_param_data(const CudaMat& blob)
    {
        return static_cast<const float*>(blob.gpu_data);
    }

    static int ctrayjitter_forward_error(const char* reason, int code = -1)
    {
        NCNN_LOGE("  *  CUDA CTRayJitter forward failed  %s", reason);
        return code;
    }

    static int ctrayjitter_finish_forward(int ret, const CudaMat& output_blob)
    {
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTRayJitter forward failed  ctrayjitter_cuda returned %d", ret);
            return ret;
        }
        if (output_blob.empty())
            return ctrayjitter_forward_error("missing output", -100);

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA CTRayJitter forward done");
        return 0;
    }

    static bool ctrayjitter_aligned(const CudaMat& blob, size_t alignment)
    {
        // Full CudaMat allocations from CUDA and the built-in pools are already aligned.
        if (blob.refcount && (!blob.allocator || blob.allocator->type != CudaAllocator::Custom))
            return true;
        return reinterpret_cast<std::uintptr_t>(blob.gpu_data) % alignment == 0;
    }

    static int ctrayjitter_check_output(const CudaMat& output)
    {
        if (output.empty())
            return ctrayjitter_forward_error("output allocation failed", -100);
        if (!ctrayjitter_aligned(output, alignof(float)))
            return ctrayjitter_forward_error("misaligned output from custom allocator");
        return 0;
    }

    static int ctrayjitter_validate(const std::vector<CudaMat>& inputs, const std::vector<CudaMat>& outputs,
        CudaCompute& cmd, const Option& opt, CudaAllocator*& allocator)
    {
        if (outputs.size() != 1)
            return ctrayjitter_forward_error("expected one output slot");
        if (!opt.use_cuda)
            return ctrayjitter_forward_error("CUDA is disabled");

        int device = -1;
        const cudaError_t status = cudaGetDevice(&device);
        if (status != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTRayJitter forward failed  cudaGetDevice  %s", cudaGetErrorString(status));
            return -2;
        }
        const size_t elemsize = sizeof(float);
        for (size_t i = 0; i < inputs.size(); ++i)
        {
            const CudaMat& m = inputs[i];
            if (&m == &outputs[0])
                return ctrayjitter_forward_error("inplace execution is not supported");
            if (m.empty() || m.elemsize != elemsize || m.dims < 1 || m.dims > 4 ||
                m.w <= 0 || m.h <= 0 || m.d <= 0 || m.c <= 0 || (m.dims < 4 && m.d != 1) ||
                (m.dims < 3 && m.c != 1) || (m.dims == 1 && m.h != 1) ||
                m.cstep > (size_t)INT_MAX / m.c || m.cstep > m.alloc_bytes / elemsize / m.c ||
                (size_t)m.w * m.h > m.cstep / m.d)
            {
                NCNN_LOGE("  *  CUDA CTRayJitter forward failed  input_blob[%zu] has invalid shape, stride or storage, expected %zu-byte elements", i, elemsize);
                return -1;
            }

            if (!ctrayjitter_aligned(m, elemsize))
            {
                NCNN_LOGE("  *  CUDA CTRayJitter forward failed  input_blob[%zu] requires %zu-byte alignment", i, elemsize);
                return -1;
            }

            cudaPointerAttributes attr{};
            const cudaError_t err = cudaPointerGetAttributes(&attr, m.gpu_data);
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA CTRayJitter forward failed  cudaPointerGetAttributes for input_blob[%zu]  %s", i, cudaGetErrorString(err));
                return -2;
            }
            if (attr.type != cudaMemoryTypeDevice || attr.device != device)
                return ctrayjitter_forward_error("input is not in device memory on the current GPU");
        }

        allocator = opt.blob_cudaallocator;
        if (!allocator && opt.use_local_pool_allocator)
        {
            allocator = cmd.blob_allocator();
            if (!allocator)
                return ctrayjitter_forward_error("command blob allocator unavailable", -100);
        }
        return 0;
    }

    CTRayJitter_cuda::CTRayJitter_cuda()
    {
        one_blob_only = false;
        support_inplace = false;
        support_cuda = true;
    }

    int CTRayJitter_cuda::load_param(const ParamDict& pd)
    {
        width = pd.get(0, 0);
        height = pd.get(1, 0);
        const int initial_seed = pd.get(2, 0);
        if (width <= 0 || height <= 0 || width > 16384 || height > 16384 ||
            pd.type(2) > 2 || initial_seed < 0 || !ctrayjitter_dynamic_param(pd, dynamic_params))
            return -1;
        seed = static_cast<unsigned int>(initial_seed);
        return 0;
    }

    int CTRayJitter_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
        CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA CTRayJitter forward  width=%d height=%d seed=%u dynamic=%d", width, height, seed, dynamic_params);
        if (input_blobs.size() != (dynamic_params ? 1u : 0u))
            return ctrayjitter_forward_error("unexpected input count");

        CudaAllocator* allocator = nullptr;
        const int status = ctrayjitter_validate(input_blobs, output_blobs, cmd, opt, allocator);
        if (status != 0)
            return status;

        if (dynamic_params && !ctrayjitter_param_shape(input_blobs[0], 1))
            return ctrayjitter_forward_error("expected a scalar frame seed");
        CudaMat& output_blob = output_blobs[0];
        output_blob.create(width, height, sizeof(float), allocator);
        const int output_status = ctrayjitter_check_output(output_blob);
        if (output_status != 0)
            return output_status;

        const int ret = ctrayjitter_cuda(output_blob, seed, dynamic_params ? ctrayjitter_param_data(input_blobs[0]) : nullptr, cmd, opt);
        return ctrayjitter_finish_forward(ret, output_blob);
    }

} // namespace ncnn

#endif // NCNN_CUDA
