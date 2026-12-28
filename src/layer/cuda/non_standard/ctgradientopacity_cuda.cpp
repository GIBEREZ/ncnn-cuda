// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctgradientopacity_cuda.h"

#if NCNN_CUDA

#include "allocator.h"
#include "command.h"
#include <climits>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace ncnn {

    static bool ctgradientopacity_param_bool(const ParamDict& pd, int id, bool& value)
    {
        const int flag = pd.get(id, pd.type(id) ? -1 : 0);
        if (flag != 0 && flag != 1)
            return false;
        value = flag != 0;
        return true;
    }

    // ncnn reserves 30 and 31. With 29=1 the last input holds per-call parameters.
    static bool ctgradientopacity_dynamic_param(const ParamDict& pd, bool& enabled)
    {
        return ctgradientopacity_param_bool(pd, 29, enabled);
    }

    // Convert integer arrays from text models by value, including type 5.
    static bool ctgradientopacity_param_array(const ParamDict& pd, int id, float* values, int capacity, int& count)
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
    static bool ctgradientopacity_param_shape(const CudaMat& blob, int count)
    {
        return count > 0 && blob.dims == 1 && blob.w == count;
    }

    static const float* ctgradientopacity_param_data(const CudaMat& blob)
    {
        return static_cast<const float*>(blob.gpu_data);
    }

    static int ctgradientopacity_forward_error(const char* reason, int code = -1)
    {
        NCNN_LOGE("  *  CUDA CTGradientOpacity forward failed  %s", reason);
        return code;
    }

    static int ctgradientopacity_finish_forward(int ret, const CudaMat& output_blob)
    {
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTGradientOpacity forward failed  ctgradientopacity_cuda returned %d", ret);
            return ret;
        }
        if (output_blob.empty())
            return ctgradientopacity_forward_error("missing output", -100);

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA CTGradientOpacity forward done");
        return 0;
    }

    static bool ctgradientopacity_aligned(const CudaMat& blob, size_t alignment)
    {
        // Full CudaMat allocations from CUDA and the built-in pools are already aligned.
        if (blob.refcount && (!blob.allocator || blob.allocator->type != CudaAllocator::Custom))
            return true;
        return reinterpret_cast<std::uintptr_t>(blob.gpu_data) % alignment == 0;
    }

    static int ctgradientopacity_check_output(const CudaMat& output)
    {
        if (output.empty())
            return ctgradientopacity_forward_error("output allocation failed", -100);
        if (!ctgradientopacity_aligned(output, alignof(float)))
            return ctgradientopacity_forward_error("misaligned output from custom allocator");
        return 0;
    }

    static int ctgradientopacity_validate(const std::vector<CudaMat>& inputs, const std::vector<CudaMat>& outputs,
        CudaCompute& cmd, const Option& opt, CudaAllocator*& allocator)
    {
        if (outputs.size() != 1)
            return ctgradientopacity_forward_error("expected one output slot");
        if (!opt.use_cuda)
            return ctgradientopacity_forward_error("CUDA is disabled");

        int device = -1;
        const cudaError_t status = cudaGetDevice(&device);
        if (status != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTGradientOpacity forward failed  cudaGetDevice  %s", cudaGetErrorString(status));
            return -2;
        }
        const size_t elemsize = sizeof(float);
        for (size_t i = 0; i < inputs.size(); ++i)
        {
            const CudaMat& m = inputs[i];
            if (&m == &outputs[0])
                return ctgradientopacity_forward_error("inplace execution is not supported");
            if (m.empty() || m.elemsize != elemsize || m.dims < 1 || m.dims > 4 ||
                m.w <= 0 || m.h <= 0 || m.d <= 0 || m.c <= 0 || (m.dims < 4 && m.d != 1) ||
                (m.dims < 3 && m.c != 1) || (m.dims == 1 && m.h != 1) ||
                m.cstep > (size_t)INT_MAX / m.c || m.cstep > m.alloc_bytes / elemsize / m.c ||
                (size_t)m.w * m.h > m.cstep / m.d)
            {
                NCNN_LOGE("  *  CUDA CTGradientOpacity forward failed  input_blob[%zu] has invalid shape, stride or storage, expected %zu-byte elements", i, elemsize);
                return -1;
            }

            if (!ctgradientopacity_aligned(m, elemsize))
            {
                NCNN_LOGE("  *  CUDA CTGradientOpacity forward failed  input_blob[%zu] requires %zu-byte alignment", i, elemsize);
                return -1;
            }

            cudaPointerAttributes attr{};
            const cudaError_t err = cudaPointerGetAttributes(&attr, m.gpu_data);
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA CTGradientOpacity forward failed  cudaPointerGetAttributes for input_blob[%zu]  %s", i, cudaGetErrorString(err));
                return -2;
            }
            if (attr.type != cudaMemoryTypeDevice || attr.device != device)
                return ctgradientopacity_forward_error("input is not in device memory on the current GPU");
        }

        allocator = opt.blob_cudaallocator;
        if (!allocator && opt.use_local_pool_allocator)
        {
            allocator = cmd.blob_allocator();
            if (!allocator)
                return ctgradientopacity_forward_error("command blob allocator unavailable", -100);
        }
        return 0;
    }

    static bool ctgradientopacity_valid_lighting(const CTGradientOpacitySettings& S)
    {
        const auto Unit = [](float Value) { return Value >= 0.f && Value <= 1.f; };
        if (!Unit(S.Ambient) || !Unit(S.Diffuse) || !Unit(S.Specular) ||
            !(S.SpecularPower > 0.f) || !std::isfinite(S.SpecularPower) ||
            S.GradientOpacityCount < 0 || S.GradientOpacityCount > S.MaxPoints)
            return false;

        for (float Component : S.LightDirection)
            if (!std::isfinite(Component))
                return false;

        for (int I = 0; I < S.GradientOpacityCount; ++I)
        {
            const CTGradientOpacityPoint& Point = S.GradientOpacity[I];
            if (!std::isfinite(Point.Magnitude) || Point.Magnitude < 0.f || !Unit(Point.Opacity) ||
                (I > 0 && Point.Magnitude <= S.GradientOpacity[I - 1].Magnitude))
                return false;
        }
        return true;
    }

    static bool ctgradientopacity_gradient_curve(CTGradientOpacitySettings& settings, const float* values, int count)
    {
        if (count < 0 || count > 2 * CTGradientOpacitySettings::MaxPoints || count % 2 != 0 || (count && !values))
            return false;
        settings.GradientOpacityCount = count / 2;
        for (int i = 0; i < settings.GradientOpacityCount; ++i)
            settings.GradientOpacity[i] = {values[i * 2], values[i * 2 + 1]};
        return ctgradientopacity_valid_lighting(settings);
    }

    CTGradientOpacity_cuda::CTGradientOpacity_cuda()
    {
        one_blob_only = false;
        support_inplace = false;
        support_cuda = true;
    }

    int CTGradientOpacity_cuda::load_param(const ParamDict& pd)
    {
        float values[2 * CTGradientOpacitySettings::MaxPoints];
        int count = 0;
        if (!ctgradientopacity_dynamic_param(pd, dynamic_params) ||
            !ctgradientopacity_param_array(pd, 0, values, 2 * CTGradientOpacitySettings::MaxPoints, count))
            return -1;
        return ctgradientopacity_gradient_curve(lighting, values, count) ? 0 : -1;
    }

    int CTGradientOpacity_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
        CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA CTGradientOpacity forward  points=%d dynamic=%d", lighting.GradientOpacityCount, dynamic_params);
        if (input_blobs.size() != (dynamic_params ? 2u : 1u))
            return ctgradientopacity_forward_error("unexpected input count");

        CudaAllocator* allocator = nullptr;
        const int status = ctgradientopacity_validate(input_blobs, output_blobs, cmd, opt, allocator);
        if (status != 0)
            return status;

        const auto& input_blob = input_blobs[0];
        if (input_blob.dims != 4 || input_blob.c != 3)
            return ctgradientopacity_forward_error("expected a three-channel 4D gradient");
        int point_count = lighting.GradientOpacityCount;
        if (dynamic_params)
        {
            const int count = input_blobs[1].w;
            if (!ctgradientopacity_param_shape(input_blobs[1], count) || count > 2 * CTGradientOpacitySettings::MaxPoints || count % 2 != 0)
                return ctgradientopacity_forward_error("expected up to 16 magnitude and opacity pairs");
            point_count = count / 2;
        }

        CudaMat& output_blob = output_blobs[0];
        output_blob.create(input_blob.w, input_blob.h, input_blob.d, 1, sizeof(float), allocator);
        const int output_status = ctgradientopacity_check_output(output_blob);
        if (output_status != 0)
            return output_status;

        const int ret = ctgradientopacity_cuda(input_blob, output_blob, lighting,
            dynamic_params ? ctgradientopacity_param_data(input_blobs[1]) : nullptr, point_count, cmd, opt);
        return ctgradientopacity_finish_forward(ret, output_blob);
    }

} // namespace ncnn

#endif // NCNN_CUDA
