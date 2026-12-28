// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctinterpolation_cuda.h"

#if NCNN_CUDA

#include "allocator.h"
#include "command.h"
#include <climits>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace ncnn {

    static bool ctinterpolation_spatial_finite(float value)
    {
        return std::isfinite(value);
    }

    static bool ctinterpolation_finite(CTInterpolationVector V)
    {
        return ctinterpolation_spatial_finite(V.X) && ctinterpolation_spatial_finite(V.Y) && ctinterpolation_spatial_finite(V.Z);
    }

    static bool ctinterpolation_valid_spacing(CTInterpolationVector S)
    {
        return ctinterpolation_finite(S) && S.X > 0.f && S.Y > 0.f && S.Z > 0.f &&
            ctinterpolation_finite({1.f / S.X, 1.f / S.Y, 1.f / S.Z});
    }

    static bool ctinterpolation_param_bool(const ParamDict& pd, int id, bool& value)
    {
        const int flag = pd.get(id, pd.type(id) ? -1 : 0);
        if (flag != 0 && flag != 1)
            return false;
        value = flag != 0;
        return true;
    }

    // ncnn reserves 30 and 31. With 29=1 the last input holds per-call parameters.
    static bool ctinterpolation_dynamic_param(const ParamDict& pd, bool& enabled)
    {
        return ctinterpolation_param_bool(pd, 29, enabled);
    }

    static bool ctinterpolation_param_spacing(const ParamDict& pd, CTInterpolationVector& spacing)
    {
        for (int i = 0; i < 3; ++i)
            if (pd.type(i) > 3)
                return false;
        spacing = {pd.get(0, 1.f), pd.get(1, 1.f), pd.get(2, 1.f)};
        return ctinterpolation_valid_spacing(spacing);
    }

    // The host validates the shape while the parameter values stay on device.
    static bool ctinterpolation_param_shape(const CudaMat& blob, int count)
    {
        return count > 0 && blob.dims == 1 && blob.w == count;
    }

    static const float* ctinterpolation_param_data(const CudaMat& blob)
    {
        return static_cast<const float*>(blob.gpu_data);
    }

    static int ctinterpolation_forward_error(const char* reason, int code = -1)
    {
        NCNN_LOGE("  *  CUDA CTInterpolation forward failed  %s", reason);
        return code;
    }

    static int ctinterpolation_finish_forward(int ret, const CudaMat& output_blob)
    {
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTInterpolation forward failed  ctinterpolation_cuda returned %d", ret);
            return ret;
        }
        if (output_blob.empty())
            return ctinterpolation_forward_error("missing output", -100);

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA CTInterpolation forward done");
        return 0;
    }

    static bool ctinterpolation_aligned(const CudaMat& blob, size_t alignment)
    {
        // Full CudaMat allocations from CUDA and the built-in pools are already aligned.
        if (blob.refcount && (!blob.allocator || blob.allocator->type != CudaAllocator::Custom))
            return true;
        return reinterpret_cast<std::uintptr_t>(blob.gpu_data) % alignment == 0;
    }

    static int ctinterpolation_check_output(const CudaMat& output)
    {
        if (output.empty())
            return ctinterpolation_forward_error("output allocation failed", -100);
        if (!ctinterpolation_aligned(output, alignof(float)))
            return ctinterpolation_forward_error("misaligned output from custom allocator");
        return 0;
    }

    static int ctinterpolation_validate(const std::vector<CudaMat>& inputs, const std::vector<CudaMat>& outputs,
        CudaCompute& cmd, const Option& opt, CudaAllocator*& allocator)
    {
        if (outputs.size() != 1)
            return ctinterpolation_forward_error("expected one output slot");
        if (!opt.use_cuda)
            return ctinterpolation_forward_error("CUDA is disabled");

        int device = -1;
        const cudaError_t status = cudaGetDevice(&device);
        if (status != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTInterpolation forward failed  cudaGetDevice  %s", cudaGetErrorString(status));
            return -2;
        }
        const size_t elemsize = sizeof(float);
        for (size_t i = 0; i < inputs.size(); ++i)
        {
            const CudaMat& m = inputs[i];
            if (&m == &outputs[0])
                return ctinterpolation_forward_error("inplace execution is not supported");
            if (m.empty() || m.elemsize != elemsize || m.dims < 1 || m.dims > 4 ||
                m.w <= 0 || m.h <= 0 || m.d <= 0 || m.c <= 0 || (m.dims < 4 && m.d != 1) ||
                (m.dims < 3 && m.c != 1) || (m.dims == 1 && m.h != 1) ||
                m.cstep > (size_t)INT_MAX / m.c || m.cstep > m.alloc_bytes / elemsize / m.c ||
                (size_t)m.w * m.h > m.cstep / m.d)
            {
                NCNN_LOGE("  *  CUDA CTInterpolation forward failed  input_blob[%zu] has invalid shape, stride or storage, expected %zu-byte elements", i, elemsize);
                return -1;
            }

            if (!ctinterpolation_aligned(m, elemsize))
            {
                NCNN_LOGE("  *  CUDA CTInterpolation forward failed  input_blob[%zu] requires %zu-byte alignment", i, elemsize);
                return -1;
            }

            cudaPointerAttributes attr{};
            const cudaError_t err = cudaPointerGetAttributes(&attr, m.gpu_data);
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA CTInterpolation forward failed  cudaPointerGetAttributes for input_blob[%zu]  %s", i, cudaGetErrorString(err));
                return -2;
            }
            if (attr.type != cudaMemoryTypeDevice || attr.device != device)
                return ctinterpolation_forward_error("input is not in device memory on the current GPU");
        }

        allocator = opt.blob_cudaallocator;
        if (!allocator && opt.use_local_pool_allocator)
        {
            allocator = cmd.blob_allocator();
            if (!allocator)
                return ctinterpolation_forward_error("command blob allocator unavailable", -100);
        }
        return 0;
    }

    CTInterpolation_cuda::CTInterpolation_cuda()
    {
        one_blob_only = false;
        support_inplace = false;
        support_cuda = true;
    }

    int CTInterpolation_cuda::load_param(const ParamDict& pd)
    {
        if (pd.type(3) > 3)
            return -1;
        fill_hu = pd.get(3, -1000.f);
        return ctinterpolation_param_spacing(pd, spacing) && std::isfinite(fill_hu) && ctinterpolation_param_bool(pd, 4, nearest) &&
            ctinterpolation_dynamic_param(pd, dynamic_params) ? 0 : -1;
    }

    int CTInterpolation_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
        CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA CTInterpolation forward  nearest=%d fill=%.4f dynamic=%d", nearest, fill_hu, dynamic_params);
        if (input_blobs.size() != (dynamic_params ? 3u : 2u))
            return ctinterpolation_forward_error("unexpected input count");

        CudaAllocator* allocator = nullptr;
        const int status = ctinterpolation_validate(input_blobs, output_blobs, cmd, opt, allocator);
        if (status != 0)
            return status;

        CudaMat& output_blob = output_blobs[0];
        if (input_blobs[0].dims != 4 || input_blobs[0].c != 1 ||
            input_blobs[1].dims != 2 || input_blobs[1].w != 3 || input_blobs[1].c != 1)
            return ctinterpolation_forward_error("expected a single-channel 4D volume and an N x 3 point matrix");

        const auto& Volume = input_blobs[0];
        const auto& Points = input_blobs[1];
        if (dynamic_params && !ctinterpolation_param_shape(input_blobs[2], 1))
            return ctinterpolation_forward_error("expected one nearest-neighbor flag");
        output_blob.create(Points.h, sizeof(float), allocator);
        const int output_status = ctinterpolation_check_output(output_blob);
        if (output_status != 0)
            return output_status;

        const int ret = ctinterpolation_cuda(Volume, Points, output_blob, spacing, nearest, fill_hu,
            dynamic_params ? ctinterpolation_param_data(input_blobs[2]) : nullptr, cmd, opt);
        return ctinterpolation_finish_forward(ret, output_blob);
    }

} // namespace ncnn

#endif // NCNN_CUDA
