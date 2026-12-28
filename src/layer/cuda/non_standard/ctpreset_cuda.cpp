// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctpreset_cuda.h"

#if NCNN_CUDA

#include "allocator.h"
#include "command.h"
#include <climits>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace ncnn {

    static bool ctpreset_param_bool(const ParamDict& pd, int id, bool& value)
    {
        const int flag = pd.get(id, pd.type(id) ? -1 : 0);
        if (flag != 0 && flag != 1)
            return false;
        value = flag != 0;
        return true;
    }

    // ncnn reserves 30 and 31. With 29=1 the last input holds per-call parameters.
    static bool ctpreset_dynamic_param(const ParamDict& pd, bool& enabled)
    {
        return ctpreset_param_bool(pd, 29, enabled);
    }

    // The host validates the shape while the parameter values stay on device.
    static bool ctpreset_param_shape(const CudaMat& blob, int count)
    {
        return count > 0 && blob.dims == 1 && blob.w == count;
    }

    static const float* ctpreset_param_data(const CudaMat& blob)
    {
        return static_cast<const float*>(blob.gpu_data);
    }

    static int ctpreset_forward_error(const char* reason, int code = -1)
    {
        NCNN_LOGE("  *  CUDA CTPreset forward failed  %s", reason);
        return code;
    }

    static int ctpreset_finish_forward(int ret, const CudaMat& output_blob)
    {
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTPreset forward failed  ctpreset_cuda returned %d", ret);
            return ret;
        }
        if (output_blob.empty())
            return ctpreset_forward_error("missing output", -100);

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA CTPreset forward done");
        return 0;
    }

    static bool ctpreset_aligned(const CudaMat& blob, size_t alignment)
    {
        // Full CudaMat allocations from CUDA and the built-in pools are already aligned.
        if (blob.refcount && (!blob.allocator || blob.allocator->type != CudaAllocator::Custom))
            return true;
        return reinterpret_cast<std::uintptr_t>(blob.gpu_data) % alignment == 0;
    }

    static int ctpreset_check_output(const CudaMat& output)
    {
        if (output.empty())
            return ctpreset_forward_error("output allocation failed", -100);
        if (!ctpreset_aligned(output, alignof(float4)))
            return ctpreset_forward_error("misaligned output from custom allocator");
        return 0;
    }

    static int ctpreset_validate(const std::vector<CudaMat>& inputs, const std::vector<CudaMat>& outputs,
        CudaCompute& cmd, const Option& opt, CudaAllocator*& allocator)
    {
        if (outputs.size() != 1)
            return ctpreset_forward_error("expected one output slot");
        if (!opt.use_cuda)
            return ctpreset_forward_error("CUDA is disabled");

        int device = -1;
        const cudaError_t status = cudaGetDevice(&device);
        if (status != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTPreset forward failed  cudaGetDevice  %s", cudaGetErrorString(status));
            return -2;
        }
        const size_t elemsize = sizeof(float);
        for (size_t i = 0; i < inputs.size(); ++i)
        {
            const CudaMat& m = inputs[i];
            if (&m == &outputs[0])
                return ctpreset_forward_error("inplace execution is not supported");
            if (m.empty() || m.elemsize != elemsize || m.dims < 1 || m.dims > 4 ||
                m.w <= 0 || m.h <= 0 || m.d <= 0 || m.c <= 0 || (m.dims < 4 && m.d != 1) ||
                (m.dims < 3 && m.c != 1) || (m.dims == 1 && m.h != 1) ||
                m.cstep > (size_t)INT_MAX / m.c || m.cstep > m.alloc_bytes / elemsize / m.c ||
                (size_t)m.w * m.h > m.cstep / m.d)
            {
                NCNN_LOGE("  *  CUDA CTPreset forward failed  input_blob[%zu] has invalid shape, stride or storage, expected %zu-byte elements", i, elemsize);
                return -1;
            }

            if (!ctpreset_aligned(m, elemsize))
            {
                NCNN_LOGE("  *  CUDA CTPreset forward failed  input_blob[%zu] requires %zu-byte alignment", i, elemsize);
                return -1;
            }

            cudaPointerAttributes attr{};
            const cudaError_t err = cudaPointerGetAttributes(&attr, m.gpu_data);
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA CTPreset forward failed  cudaPointerGetAttributes for input_blob[%zu]  %s", i, cudaGetErrorString(err));
                return -2;
            }
            if (attr.type != cudaMemoryTypeDevice || attr.device != device)
                return ctpreset_forward_error("input is not in device memory on the current GPU");
        }

        allocator = opt.blob_cudaallocator;
        if (!allocator && opt.use_local_pool_allocator)
        {
            allocator = cmd.blob_allocator();
            if (!allocator)
                return ctpreset_forward_error("command blob allocator unavailable", -100);
        }
        return 0;
    }

    // Use the same validation for static host parameters and dynamic device parameters.
    static bool ctpreset_table_finite(float value)
    {
        return std::isfinite(value);
    }

    static bool ctpreset_set_table_transform(CTPresetTableDomain& D, const float* values)
    {
        if (values[4] != 0.f && values[4] != 1.f)
            return false;
        D.OpacityScale = values[0];
        D.ShiftHU = values[1];
        D.Stretch = values[2];
        D.PivotHU = values[3];
        D.MinVisibleHU = values[4] == 1.f ? values[5] : D.MinHU;
        D.MaxVisibleHU = values[4] == 1.f ? values[6] : D.MaxHU;
        return ctpreset_table_finite(D.Stretch) && D.Stretch > 0.f &&
            ctpreset_table_finite(D.OpacityScale) && D.OpacityScale >= 0.f &&
            ctpreset_table_finite((D.MinHU - D.ShiftHU - D.PivotHU) / D.Stretch + D.PivotHU) &&
            ctpreset_table_finite((D.MaxHU - D.ShiftHU - D.PivotHU) / D.Stretch + D.PivotHU) &&
            ctpreset_table_finite(D.MinVisibleHU) && ctpreset_table_finite(D.MaxVisibleHU) && D.MinVisibleHU <= D.MaxVisibleHU;
    }

    // Parameters 0 through 9 are shared. Dynamic values override 3 through 9.
    static bool ctpreset_load_table_domain(const ParamDict& pd, CTPresetTableDomain& D)
    {
        bool threshold;
        if (!ctpreset_param_bool(pd, 7, threshold))
            return false;
        for (int id = 1; id <= 9; ++id)
            if (pd.type(id) > 3)
                return false;
        D.Size = pd.get(0, pd.type(0) ? 0 : 4096);
        D.MinHU = pd.get(1, -1024.f);
        D.MaxHU = pd.get(2, 3071.f);
        const float values[] = {pd.get(3, 1.f), pd.get(4, 0.f), pd.get(5, 1.f), pd.get(6, 0.f),
            threshold ? 1.f : 0.f, pd.get(8, -1024.f), pd.get(9, 3071.f)};
        return D.Size >= 2 && D.Size <= 65536 && D.MinHU < D.MaxHU &&
            std::isfinite(D.MaxHU - D.MinHU) && ctpreset_set_table_transform(D, values);
    }

    CTPreset_cuda::CTPreset_cuda()
    {
        one_blob_only = false;
        support_inplace = false;
        support_cuda = true;
    }

    int CTPreset_cuda::load_param(const ParamDict& pd)
    {
        preset = static_cast<CTPresetType>(pd.get(10, pd.type(10) ? -1 : 0));
        if (preset < CTPresetType::Bone || preset > CTPresetType::Air ||
            !ctpreset_dynamic_param(pd, dynamic_params) || !ctpreset_load_table_domain(pd, domain))
            return -1;
        return 0;
    }

    int CTPreset_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
        CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA CTPreset forward  size=%d preset=%d dynamic=%d", domain.Size, (int)preset, dynamic_params);
        if (input_blobs.size() != (dynamic_params ? 1u : 0u))
            return ctpreset_forward_error("unexpected input count");

        CudaAllocator* allocator = nullptr;
        const int status = ctpreset_validate(input_blobs, output_blobs, cmd, opt, allocator);
        if (status != 0)
            return status;

        if (dynamic_params && !ctpreset_param_shape(input_blobs[0], 8))
            return ctpreset_forward_error("expected eight preset parameters");

        CudaMat& output_blob = output_blobs[0];
        output_blob.create(4, domain.Size, sizeof(float), allocator);
        const int output_status = ctpreset_check_output(output_blob);
        if (output_status != 0)
            return output_status;

        const int ret = ctpreset_cuda(output_blob, domain, preset, dynamic_params ? ctpreset_param_data(input_blobs[0]) : nullptr, cmd, opt);
        return ctpreset_finish_forward(ret, output_blob);
    }

} // namespace ncnn

#endif // NCNN_CUDA
