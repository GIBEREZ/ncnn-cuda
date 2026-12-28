// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctclipping_cuda.h"

#if NCNN_CUDA

#include "allocator.h"
#include "command.h"
#include <climits>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace ncnn {

    static bool ctclipping_spatial_finite(float value)
    {
        return std::isfinite(value);
    }

    static bool ctclipping_finite(CTClippingVector V)
    {
        return ctclipping_spatial_finite(V.X) && ctclipping_spatial_finite(V.Y) && ctclipping_spatial_finite(V.Z);
    }

    static bool ctclipping_valid_spacing(CTClippingVector S)
    {
        return ctclipping_finite(S) && S.X > 0.f && S.Y > 0.f && S.Z > 0.f &&
            ctclipping_finite({1.f / S.X, 1.f / S.Y, 1.f / S.Z});
    }

    static bool ctclipping_valid_planes(const CTClippingSettings& S)
    {
        if (S.PlaneCount < 0 || S.PlaneCount > int(sizeof(S.Planes) / sizeof(S.Planes[0])))
            return false;
        for (int I = 0; I < S.PlaneCount; ++I)
        {
            const auto& N = S.Planes[I].Normal;
            if (!ctclipping_finite(N) || (N.X == 0.f && N.Y == 0.f && N.Z == 0.f) || !ctclipping_spatial_finite(S.Planes[I].OffsetMm))
                return false;
        }
        return true;
    }

    // Six box bounds followed by zero or more groups of plane normal XYZ and offset in mm.
    static bool ctclipping_set_clip(const float* values, int count, CTClippingVector& lo, CTClippingVector& hi,
        CTClippingSettings& settings)
    {
        if (!values || count < 6 || (count - 6) % 4 != 0 ||
            (count - 6) / 4 > int(sizeof(settings.Planes) / sizeof(settings.Planes[0])))
            return false;
        for (int i = 0; i < 3; ++i)
            if (!(0.f <= values[i] && values[i] < values[i + 3] && values[i + 3] <= 1.f))
                return false;

        lo = {values[0], values[1], values[2]};
        hi = {values[3], values[4], values[5]};
        settings.PlaneCount = (count - 6) / 4;
        for (int i = 0; i < settings.PlaneCount; ++i)
        {
            const float* plane = values + 6 + 4 * i;
            settings.Planes[i] = {{plane[0], plane[1], plane[2]}, plane[3]};
        }
        return ctclipping_valid_planes(settings);
    }

    static bool ctclipping_param_bool(const ParamDict& pd, int id, bool& value)
    {
        const int flag = pd.get(id, pd.type(id) ? -1 : 0);
        if (flag != 0 && flag != 1)
            return false;
        value = flag != 0;
        return true;
    }

    // ncnn reserves 30 and 31. With 29=1 the last input holds per-call parameters.
    static bool ctclipping_dynamic_param(const ParamDict& pd, bool& enabled)
    {
        return ctclipping_param_bool(pd, 29, enabled);
    }

    static bool ctclipping_param_spacing(const ParamDict& pd, CTClippingVector& spacing)
    {
        for (int i = 0; i < 3; ++i)
            if (pd.type(i) > 3)
                return false;
        spacing = {pd.get(0, 1.f), pd.get(1, 1.f), pd.get(2, 1.f)};
        return ctclipping_valid_spacing(spacing);
    }

    // Convert integer arrays from text models by value, including type 5.
    static bool ctclipping_param_array(const ParamDict& pd, int id, float* values, int capacity, int& count)
    {
        count = 0;
        const int type = pd.type(id);
        if (type == 0)
            return true;
        const Mat array = pd.get(id, Mat());
        if (array.empty() || array.dims != 1 || array.elemsize != sizeof(float) ||
            array.elempack != 1 || array.w <= 0 || array.w > capacity)
            return false;
        for (int i = 0; i < array.w; ++i)
        {
            values[i] = type == 5 ? static_cast<float>(static_cast<const int*>(array.data)[i])
                                  : static_cast<const float*>(array.data)[i];
            if (!std::isfinite(values[i]))
                return false;
        }
        count = array.w;
        return true;
    }

    // The host validates the shape while the parameter values stay on device.
    static bool ctclipping_param_shape(const CudaMat& blob, int count)
    {
        return count > 0 && blob.dims == 1 && blob.w == count;
    }

    static const float* ctclipping_param_data(const CudaMat& blob)
    {
        return static_cast<const float*>(blob.gpu_data);
    }

    static int ctclipping_forward_error(const char* reason, int code = -1)
    {
        NCNN_LOGE("  *  CUDA CTClipping forward failed  %s", reason);
        return code;
    }

    static int ctclipping_finish_forward(int ret, const CudaMat& output_blob)
    {
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTClipping forward failed  ctclipping_cuda returned %d", ret);
            return ret;
        }
        if (output_blob.empty())
            return ctclipping_forward_error("missing output", -100);

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA CTClipping forward done");
        return 0;
    }

    static bool ctclipping_aligned(const CudaMat& blob, size_t alignment)
    {
        // Full CudaMat allocations from CUDA and the built-in pools are already aligned.
        if (blob.refcount && (!blob.allocator || blob.allocator->type != CudaAllocator::Custom))
            return true;
        return reinterpret_cast<std::uintptr_t>(blob.gpu_data) % alignment == 0;
    }

    static int ctclipping_check_output(const CudaMat& output)
    {
        if (output.empty())
            return ctclipping_forward_error("output allocation failed", -100);
        if (!ctclipping_aligned(output, alignof(float)))
            return ctclipping_forward_error("misaligned output from custom allocator");
        return 0;
    }

    static int ctclipping_validate(const std::vector<CudaMat>& inputs, const std::vector<CudaMat>& outputs,
        CudaCompute& cmd, const Option& opt, CudaAllocator*& allocator)
    {
        if (outputs.size() != 1)
            return ctclipping_forward_error("expected one output slot");
        if (!opt.use_cuda)
            return ctclipping_forward_error("CUDA is disabled");

        int device = -1;
        const cudaError_t status = cudaGetDevice(&device);
        if (status != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTClipping forward failed  cudaGetDevice  %s", cudaGetErrorString(status));
            return -2;
        }
        const size_t elemsize = sizeof(float);
        for (size_t i = 0; i < inputs.size(); ++i)
        {
            const CudaMat& m = inputs[i];
            if (&m == &outputs[0])
                return ctclipping_forward_error("inplace execution is not supported");
            if (m.empty() || m.elemsize != elemsize || m.dims < 1 || m.dims > 4 ||
                m.w <= 0 || m.h <= 0 || m.d <= 0 || m.c <= 0 || (m.dims < 4 && m.d != 1) ||
                (m.dims < 3 && m.c != 1) || (m.dims == 1 && m.h != 1) ||
                m.cstep > (size_t)INT_MAX / m.c || m.cstep > m.alloc_bytes / elemsize / m.c ||
                (size_t)m.w * m.h > m.cstep / m.d)
            {
                NCNN_LOGE("  *  CUDA CTClipping forward failed  input_blob[%zu] has invalid shape, stride or storage, expected %zu-byte elements", i, elemsize);
                return -1;
            }

            if (!ctclipping_aligned(m, elemsize))
            {
                NCNN_LOGE("  *  CUDA CTClipping forward failed  input_blob[%zu] requires %zu-byte alignment", i, elemsize);
                return -1;
            }

            cudaPointerAttributes attr{};
            const cudaError_t err = cudaPointerGetAttributes(&attr, m.gpu_data);
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA CTClipping forward failed  cudaPointerGetAttributes for input_blob[%zu]  %s", i, cudaGetErrorString(err));
                return -2;
            }
            if (attr.type != cudaMemoryTypeDevice || attr.device != device)
                return ctclipping_forward_error("input is not in device memory on the current GPU");
        }

        allocator = opt.blob_cudaallocator;
        if (!allocator && opt.use_local_pool_allocator)
        {
            allocator = cmd.blob_allocator();
            if (!allocator)
                return ctclipping_forward_error("command blob allocator unavailable", -100);
        }
        return 0;
    }

    CTClipping_cuda::CTClipping_cuda()
    {
        one_blob_only = false;
        support_inplace = false;
        support_cuda = true;
    }

    int CTClipping_cuda::load_param(const ParamDict& pd)
    {
        if (pd.type(3) > 3)
            return -1;
        clip_min = {};
        clip_max = {1.f, 1.f, 1.f};
        spatial = {};
        spatial.FillHU = pd.get(3, -1000.f);
        if (!ctclipping_param_spacing(pd, spacing) || !std::isfinite(spatial.FillHU) ||
            !ctclipping_dynamic_param(pd, dynamic_params))
            return -1;
        if (pd.type(4))
        {
            float values[30];
            int count = 0;
            if (!ctclipping_param_array(pd, 4, values, 30, count) ||
                !ctclipping_set_clip(values, count, clip_min, clip_max, spatial))
                return -1;
        }
        return 0;
    }

    int CTClipping_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
        CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA CTClipping forward  fill=%.4f planes=%d dynamic=%d", spatial.FillHU, spatial.PlaneCount, dynamic_params);
        if (input_blobs.size() != (dynamic_params ? 2u : 1u))
            return ctclipping_forward_error("unexpected input count");

        CudaAllocator* allocator = nullptr;
        const int status = ctclipping_validate(input_blobs, output_blobs, cmd, opt, allocator);
        if (status != 0)
            return status;

        const auto& input_blob = input_blobs[0];
        if (input_blob.dims != 4 || input_blob.c != 1)
            return ctclipping_forward_error("expected a single-channel 4D volume");

        const int count = dynamic_params ? input_blobs[1].w : 0;
        if (dynamic_params && (!ctclipping_param_shape(input_blobs[1], count) || count < 6 ||
            count > 30 || (count - 6) % 4 != 0))
            return ctclipping_forward_error("expected six clipping bounds followed by up to six planes");
        CudaMat& output_blob = output_blobs[0];
        output_blob.create_like(input_blob, allocator);
        const int output_status = ctclipping_check_output(output_blob);
        if (output_status != 0)
            return output_status;

        const int ret = ctclipping_cuda(input_blob, output_blob, spacing, clip_min, clip_max, spatial,
            dynamic_params ? ctclipping_param_data(input_blobs[1]) : nullptr, count, cmd, opt);
        return ctclipping_finish_forward(ret, output_blob);
    }

} // namespace ncnn

#endif // NCNN_CUDA
