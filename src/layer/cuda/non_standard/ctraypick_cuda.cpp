// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctraypick_cuda.h"

#if NCNN_CUDA

#include "allocator.h"
#include "command.h"
#include <climits>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace ncnn {

    static bool ctraypick_spatial_finite(float value)
    {
        return std::isfinite(value);
    }

    static bool ctraypick_finite(CTRayPickVector V)
    {
        return ctraypick_spatial_finite(V.X) && ctraypick_spatial_finite(V.Y) && ctraypick_spatial_finite(V.Z);
    }

    static bool ctraypick_valid_spacing(CTRayPickVector S)
    {
        return ctraypick_finite(S) && S.X > 0.f && S.Y > 0.f && S.Z > 0.f &&
            ctraypick_finite({1.f / S.X, 1.f / S.Y, 1.f / S.Z});
    }

    // The kernel fills InverseSpacing before sampling.
    static CTRayPickGrid ctraypick_make_grid(const void* Data, int W, int H, int D)
    {
        return {static_cast<const float*>(Data), W, H, D, {}};
    }

    static bool ctraypick_param_bool(const ParamDict& pd, int id, bool& value)
    {
        const int flag = pd.get(id, pd.type(id) ? -1 : 0);
        if (flag != 0 && flag != 1)
            return false;
        value = flag != 0;
        return true;
    }

    // ncnn reserves 30 and 31. With 29=1 the last input holds per-call parameters.
    static bool ctraypick_dynamic_param(const ParamDict& pd, bool& enabled)
    {
        return ctraypick_param_bool(pd, 29, enabled);
    }

    static bool ctraypick_param_spacing(const ParamDict& pd, CTRayPickVector& spacing)
    {
        for (int i = 0; i < 3; ++i)
            if (pd.type(i) > 3)
                return false;
        spacing = {pd.get(0, 1.f), pd.get(1, 1.f), pd.get(2, 1.f)};
        return ctraypick_valid_spacing(spacing);
    }

    // The host validates the shape while the parameter values stay on device.
    static bool ctraypick_param_shape(const CudaMat& blob, int count)
    {
        return count > 0 && blob.dims == 1 && blob.w == count;
    }

    static const float* ctraypick_param_data(const CudaMat& blob)
    {
        return static_cast<const float*>(blob.gpu_data);
    }

    static int ctraypick_forward_error(const char* reason, int code = -1)
    {
        NCNN_LOGE("  *  CUDA CTRayPick forward failed  %s", reason);
        return code;
    }

    static int ctraypick_finish_forward(int ret, const CudaMat& output_blob)
    {
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTRayPick forward failed  ctraypick_cuda returned %d", ret);
            return ret;
        }
        if (output_blob.empty())
            return ctraypick_forward_error("missing output", -100);

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA CTRayPick forward done");
        return 0;
    }

    static bool ctraypick_aligned(const CudaMat& blob, size_t alignment)
    {
        // Full CudaMat allocations from CUDA and the built-in pools are already aligned.
        if (blob.refcount && (!blob.allocator || blob.allocator->type != CudaAllocator::Custom))
            return true;
        return reinterpret_cast<std::uintptr_t>(blob.gpu_data) % alignment == 0;
    }

    static int ctraypick_check_output(const CudaMat& output)
    {
        if (output.empty())
            return ctraypick_forward_error("output allocation failed", -100);
        if (!ctraypick_aligned(output, alignof(float)))
            return ctraypick_forward_error("misaligned output from custom allocator");
        return 0;
    }

    static int ctraypick_validate(const std::vector<CudaMat>& inputs, const std::vector<CudaMat>& outputs,
        CudaCompute& cmd, const Option& opt, CudaAllocator*& allocator)
    {
        if (outputs.size() != 1)
            return ctraypick_forward_error("expected one output slot");
        if (!opt.use_cuda)
            return ctraypick_forward_error("CUDA is disabled");

        int device = -1;
        const cudaError_t status = cudaGetDevice(&device);
        if (status != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTRayPick forward failed  cudaGetDevice  %s", cudaGetErrorString(status));
            return -2;
        }
        const size_t elemsize = sizeof(float);
        for (size_t i = 0; i < inputs.size(); ++i)
        {
            const CudaMat& m = inputs[i];
            if (&m == &outputs[0])
                return ctraypick_forward_error("inplace execution is not supported");
            if (m.empty() || m.elemsize != elemsize || m.dims < 1 || m.dims > 4 ||
                m.w <= 0 || m.h <= 0 || m.d <= 0 || m.c <= 0 || (m.dims < 4 && m.d != 1) ||
                (m.dims < 3 && m.c != 1) || (m.dims == 1 && m.h != 1) ||
                m.cstep > (size_t)INT_MAX / m.c || m.cstep > m.alloc_bytes / elemsize / m.c ||
                (size_t)m.w * m.h > m.cstep / m.d)
            {
                NCNN_LOGE("  *  CUDA CTRayPick forward failed  input_blob[%zu] has invalid shape, stride or storage, expected %zu-byte elements", i, elemsize);
                return -1;
            }

            if (!ctraypick_aligned(m, elemsize))
            {
                NCNN_LOGE("  *  CUDA CTRayPick forward failed  input_blob[%zu] requires %zu-byte alignment", i, elemsize);
                return -1;
            }

            cudaPointerAttributes attr{};
            const cudaError_t err = cudaPointerGetAttributes(&attr, m.gpu_data);
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA CTRayPick forward failed  cudaPointerGetAttributes for input_blob[%zu]  %s", i, cudaGetErrorString(err));
                return -2;
            }
            if (attr.type != cudaMemoryTypeDevice || attr.device != device)
                return ctraypick_forward_error("input is not in device memory on the current GPU");
        }

        allocator = opt.blob_cudaallocator;
        if (!allocator && opt.use_local_pool_allocator)
        {
            allocator = cmd.blob_allocator();
            if (!allocator)
                return ctraypick_forward_error("command blob allocator unavailable", -100);
        }
        return 0;
    }

    static bool ctraypick_make_ray_volume(const CudaMat& Volume, const CudaMat* Table, CTRayPickVector Spacing,
        float MinHU, float MaxHU, CTRayPickVolume& Out)
    {
        if (Volume.dims != 4 || Volume.c != 1 || !ctraypick_valid_spacing(Spacing))
            return false;
        Out.Grid = ctraypick_make_grid(Volume.gpu_data, Volume.w, Volume.h, Volume.d);
        if (!Table)
            return true;
        const float Range = MaxHU - MinHU;
        if (!(Range > 0.f) || !std::isfinite(Range) || !std::isfinite(1.f / Range) ||
            Table->dims != 2 || Table->w != 4 || Table->h < 2 || Table->h > 16777216 ||
            !ctraypick_aligned(*Table, alignof(float4)))
            return false;
        Out.Table = static_cast<const float*>(Table->gpu_data);
        Out.Last = Table->h - 1;
        Out.MinHU = MinHU;
        Out.MaxHU = MaxHU;
        return true;
    }

    CTRayPick_cuda::CTRayPick_cuda()
    {
        one_blob_only = false;
        support_inplace = false;
        support_cuda = true;
    }

    int CTRayPick_cuda::load_param(const ParamDict& pd)
    {
        bool dynamic_params = false;
        return ctraypick_dynamic_param(pd, dynamic_params) && dynamic_params && ctraypick_param_spacing(pd, spacing) ? 0 : -1;
    }

    int CTRayPick_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
        CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA CTRayPick forward  spacing=%.4f,%.4f,%.4f", spacing.X, spacing.Y, spacing.Z);
        if (input_blobs.size() != 3)
            return ctraypick_forward_error("unexpected input count");

        CudaAllocator* allocator = nullptr;
        const int status = ctraypick_validate(input_blobs, output_blobs, cmd, opt, allocator);
        if (status != 0)
            return status;

        CTRayPickFrame frame{};
        frame.Settings.SpacingMm = spacing;
        if (!ctraypick_param_shape(input_blobs[2], 6) ||
            !ctraypick_make_ray_volume(input_blobs[0], &input_blobs[1], spacing,
                frame.Settings.MinHU, frame.Settings.MaxHU, frame.Primary))
            return ctraypick_forward_error("expected a scalar volume, a transfer table and a six-component ray");

        auto& output_blob = output_blobs[0];
        output_blob.create(1, sizeof(float), allocator);
        const int output_status = ctraypick_check_output(output_blob);
        if (output_status != 0)
            return output_status;
        frame.Output = static_cast<float*>(output_blob.gpu_data);

        const int ret = ctraypick_cuda(frame, ctraypick_param_data(input_blobs[2]), cmd, opt);
        return ctraypick_finish_forward(ret, output_blob);
    }

} // namespace ncnn

#endif // NCNN_CUDA
