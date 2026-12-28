// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctgradient_cuda.h"

#if NCNN_CUDA

#include "allocator.h"
#include "command.h"
#include <climits>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace ncnn {

    static bool ctgradient_spatial_finite(float value)
    {
        return std::isfinite(value);
    }

    static bool ctgradient_finite(CTGradientVector V)
    {
        return ctgradient_spatial_finite(V.X) && ctgradient_spatial_finite(V.Y) && ctgradient_spatial_finite(V.Z);
    }

    static bool ctgradient_valid_spacing(CTGradientVector S)
    {
        return ctgradient_finite(S) && S.X > 0.f && S.Y > 0.f && S.Z > 0.f &&
            ctgradient_finite({1.f / S.X, 1.f / S.Y, 1.f / S.Z});
    }

    static bool ctgradient_param_bool(const ParamDict& pd, int id, bool& value)
    {
        const int flag = pd.get(id, pd.type(id) ? -1 : 0);
        if (flag != 0 && flag != 1)
            return false;
        value = flag != 0;
        return true;
    }

    // ncnn reserves 30 and 31. With 29=1 the last input holds per-call parameters.
    static bool ctgradient_dynamic_param(const ParamDict& pd, bool& enabled)
    {
        return ctgradient_param_bool(pd, 29, enabled);
    }

    static bool ctgradient_param_spacing(const ParamDict& pd, CTGradientVector& spacing)
    {
        for (int i = 0; i < 3; ++i)
            if (pd.type(i) > 3)
                return false;
        spacing = {pd.get(0, 1.f), pd.get(1, 1.f), pd.get(2, 1.f)};
        return ctgradient_valid_spacing(spacing);
    }

    // The host validates the shape while the parameter values stay on device.
    static bool ctgradient_param_shape(const CudaMat& blob, int count)
    {
        return count > 0 && blob.dims == 1 && blob.w == count;
    }

    static const float* ctgradient_param_data(const CudaMat& blob)
    {
        return static_cast<const float*>(blob.gpu_data);
    }

    static int ctgradient_forward_error(const char* reason, int code = -1)
    {
        NCNN_LOGE("  *  CUDA CTGradient forward failed  %s", reason);
        return code;
    }

    static int ctgradient_finish_forward(int ret, const CudaMat& output_blob)
    {
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTGradient forward failed  ctgradient_cuda returned %d", ret);
            return ret;
        }
        if (output_blob.empty())
            return ctgradient_forward_error("missing output", -100);

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA CTGradient forward done");
        return 0;
    }

    static bool ctgradient_aligned(const CudaMat& blob, size_t alignment)
    {
        // Full CudaMat allocations from CUDA and the built-in pools are already aligned.
        if (blob.refcount && (!blob.allocator || blob.allocator->type != CudaAllocator::Custom))
            return true;
        return reinterpret_cast<std::uintptr_t>(blob.gpu_data) % alignment == 0;
    }

    static int ctgradient_check_output(const CudaMat& output)
    {
        if (output.empty())
            return ctgradient_forward_error("output allocation failed", -100);
        if (!ctgradient_aligned(output, alignof(float)))
            return ctgradient_forward_error("misaligned output from custom allocator");
        return 0;
    }

    static int ctgradient_validate_inputs(const CudaMat* inputs, size_t count, const CudaMat& output,
        size_t elemsize, CudaCompute& cmd, const Option& opt, CudaAllocator*& allocator)
    {
        if (!opt.use_cuda)
            return ctgradient_forward_error("CUDA is disabled");

        int device = -1;
        const cudaError_t status = cudaGetDevice(&device);
        if (status != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTGradient forward failed  cudaGetDevice  %s", cudaGetErrorString(status));
            return -2;
        }
        for (size_t i = 0; i < count; ++i)
        {
            const CudaMat& m = inputs[i];
            if (&m == &output)
                return ctgradient_forward_error("inplace execution is not supported");
            if (m.empty() || m.elemsize != elemsize || m.dims < 1 || m.dims > 4 ||
                m.w <= 0 || m.h <= 0 || m.d <= 0 || m.c <= 0 || (m.dims < 4 && m.d != 1) ||
                (m.dims < 3 && m.c != 1) || (m.dims == 1 && m.h != 1) ||
                m.cstep > (size_t)INT_MAX / m.c || m.cstep > m.alloc_bytes / elemsize / m.c ||
                (size_t)m.w * m.h > m.cstep / m.d)
            {
                NCNN_LOGE("  *  CUDA CTGradient forward failed  input_blob[%zu] has invalid shape, stride or storage, expected %zu-byte elements", i, elemsize);
                return -1;
            }

            if (!ctgradient_aligned(m, elemsize))
            {
                NCNN_LOGE("  *  CUDA CTGradient forward failed  input_blob[%zu] requires %zu-byte alignment", i, elemsize);
                return -1;
            }

            cudaPointerAttributes attr{};
            const cudaError_t err = cudaPointerGetAttributes(&attr, m.gpu_data);
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA CTGradient forward failed  cudaPointerGetAttributes for input_blob[%zu]  %s", i, cudaGetErrorString(err));
                return -2;
            }
            if (attr.type != cudaMemoryTypeDevice || attr.device != device)
                return ctgradient_forward_error("input is not in device memory on the current GPU");
        }

        allocator = opt.blob_cudaallocator;
        if (!allocator && opt.use_local_pool_allocator)
        {
            allocator = cmd.blob_allocator();
            if (!allocator)
                return ctgradient_forward_error("command blob allocator unavailable", -100);
        }
        return 0;
    }

    static int ctgradient_validate(const std::vector<CudaMat>& inputs, const std::vector<CudaMat>& outputs,
        CudaCompute& cmd, const Option& opt, CudaAllocator*& allocator)
    {
        if (outputs.size() != 1)
            return ctgradient_forward_error("expected one output slot");
        return ctgradient_validate_inputs(inputs.data(), inputs.size(), outputs[0], sizeof(float), cmd, opt, allocator);
    }

    CTGradient_cuda::CTGradient_cuda()
    {
        one_blob_only = true;
        support_inplace = false;
        support_cuda = true;
    }

    int CTGradient_cuda::load_param(const ParamDict& pd)
    {
        bool dynamic_params = false;
        if (!ctgradient_param_spacing(pd, spacing) || !ctgradient_dynamic_param(pd, dynamic_params))
            return -1;
        one_blob_only = !dynamic_params;
        return 0;
    }

    static int ctgradient_run_gradient(const CudaMat& input_blob, CudaMat& output_blob, CudaAllocator* allocator,
                               CTGradientVector spacing, const float* params, CudaCompute& cmd, const Option& opt)
    {
        if (input_blob.dims != 4 || input_blob.c != 1)
            return ctgradient_forward_error("expected a single-channel 4D volume");

        output_blob.create(input_blob.w, input_blob.h, input_blob.d, 3, sizeof(float), allocator);
        const int output_status = ctgradient_check_output(output_blob);
        if (output_status != 0)
            return output_status;

        const int ret = ctgradient_cuda(input_blob, output_blob, spacing, params, cmd, opt);
        return ctgradient_finish_forward(ret, output_blob);
    }

    int CTGradient_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA CTGradient forward  spacing=%.4f,%.4f,%.4f", spacing.X, spacing.Y, spacing.Z);
        if (!one_blob_only)
            return ctgradient_forward_error("missing dynamic spacing input");

        CudaAllocator* allocator = nullptr;
        const int status = ctgradient_validate_inputs(&input_blob, 1, output_blob, sizeof(float), cmd, opt, allocator);
        if (status != 0)
            return status;

        return ctgradient_run_gradient(input_blob, output_blob, allocator, spacing, nullptr, cmd, opt);
    }

    int CTGradient_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
        CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA CTGradient forward  dynamic=1");
        if (one_blob_only || input_blobs.size() != 2)
            return ctgradient_forward_error("expected a volume and dynamic spacing");

        CudaAllocator* allocator = nullptr;
        const int status = ctgradient_validate(input_blobs, output_blobs, cmd, opt, allocator);
        if (status != 0)
            return status;
        if (!ctgradient_param_shape(input_blobs[1], 3))
            return ctgradient_forward_error("expected three spacing values");

        return ctgradient_run_gradient(input_blobs[0], output_blobs[0], allocator, spacing, ctgradient_param_data(input_blobs[1]), cmd, opt);
    }

} // namespace ncnn

#endif // NCNN_CUDA
