// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "cttransferfunction_cuda.h"

#if NCNN_CUDA

#include "allocator.h"
#include "command.h"
#include <climits>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace ncnn {

    static bool cttransferfunction_param_bool(const ParamDict& pd, int id, bool& value)
    {
        const int flag = pd.get(id, pd.type(id) ? -1 : 0);
        if (flag != 0 && flag != 1)
            return false;
        value = flag != 0;
        return true;
    }

    // ncnn reserves 30 and 31. With 29=1 the last input holds per-call parameters.
    static bool cttransferfunction_dynamic_param(const ParamDict& pd, bool& enabled)
    {
        return cttransferfunction_param_bool(pd, 29, enabled);
    }

    // Convert integer arrays from text models by value, including type 5.
    static bool cttransferfunction_param_array(const ParamDict& pd, int id, float* values, int capacity, int& count)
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
    static bool cttransferfunction_param_shape(const CudaMat& blob, int count)
    {
        return count > 0 && blob.dims == 1 && blob.w == count;
    }

    static const float* cttransferfunction_param_data(const CudaMat& blob)
    {
        return static_cast<const float*>(blob.gpu_data);
    }

    static int cttransferfunction_forward_error(const char* reason, int code = -1)
    {
        NCNN_LOGE("  *  CUDA CTTransferFunction forward failed  %s", reason);
        return code;
    }

    static int cttransferfunction_finish_forward(int ret, const CudaMat& output_blob)
    {
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTTransferFunction forward failed  cttransferfunction_cuda returned %d", ret);
            return ret;
        }
        if (output_blob.empty())
            return cttransferfunction_forward_error("missing output", -100);

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA CTTransferFunction forward done");
        return 0;
    }

    static bool cttransferfunction_aligned(const CudaMat& blob, size_t alignment)
    {
        // Full CudaMat allocations from CUDA and the built-in pools are already aligned.
        if (blob.refcount && (!blob.allocator || blob.allocator->type != CudaAllocator::Custom))
            return true;
        return reinterpret_cast<std::uintptr_t>(blob.gpu_data) % alignment == 0;
    }

    static int cttransferfunction_check_output(const CudaMat& output)
    {
        if (output.empty())
            return cttransferfunction_forward_error("output allocation failed", -100);
        if (!cttransferfunction_aligned(output, alignof(float4)))
            return cttransferfunction_forward_error("misaligned output from custom allocator");
        return 0;
    }

    static int cttransferfunction_validate(const std::vector<CudaMat>& inputs, const std::vector<CudaMat>& outputs,
        CudaCompute& cmd, const Option& opt, CudaAllocator*& allocator)
    {
        if (outputs.size() != 1)
            return cttransferfunction_forward_error("expected one output slot");
        if (!opt.use_cuda)
            return cttransferfunction_forward_error("CUDA is disabled");

        int device = -1;
        const cudaError_t status = cudaGetDevice(&device);
        if (status != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTTransferFunction forward failed  cudaGetDevice  %s", cudaGetErrorString(status));
            return -2;
        }
        const size_t elemsize = sizeof(float);
        for (size_t i = 0; i < inputs.size(); ++i)
        {
            const CudaMat& m = inputs[i];
            if (&m == &outputs[0])
                return cttransferfunction_forward_error("inplace execution is not supported");
            if (m.empty() || m.elemsize != elemsize || m.dims < 1 || m.dims > 4 ||
                m.w <= 0 || m.h <= 0 || m.d <= 0 || m.c <= 0 || (m.dims < 4 && m.d != 1) ||
                (m.dims < 3 && m.c != 1) || (m.dims == 1 && m.h != 1) ||
                m.cstep > (size_t)INT_MAX / m.c || m.cstep > m.alloc_bytes / elemsize / m.c ||
                (size_t)m.w * m.h > m.cstep / m.d)
            {
                NCNN_LOGE("  *  CUDA CTTransferFunction forward failed  input_blob[%zu] has invalid shape, stride or storage, expected %zu-byte elements", i, elemsize);
                return -1;
            }

            if (!cttransferfunction_aligned(m, elemsize))
            {
                NCNN_LOGE("  *  CUDA CTTransferFunction forward failed  input_blob[%zu] requires %zu-byte alignment", i, elemsize);
                return -1;
            }

            cudaPointerAttributes attr{};
            const cudaError_t err = cudaPointerGetAttributes(&attr, m.gpu_data);
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA CTTransferFunction forward failed  cudaPointerGetAttributes for input_blob[%zu]  %s", i, cudaGetErrorString(err));
                return -2;
            }
            if (attr.type != cudaMemoryTypeDevice || attr.device != device)
                return cttransferfunction_forward_error("input is not in device memory on the current GPU");
        }

        allocator = opt.blob_cudaallocator;
        if (!allocator && opt.use_local_pool_allocator)
        {
            allocator = cmd.blob_allocator();
            if (!allocator)
                return cttransferfunction_forward_error("command blob allocator unavailable", -100);
        }
        return 0;
    }

    // Use the same validation for static host parameters and dynamic device parameters.
    static bool cttransferfunction_table_finite(float value)
    {
        return std::isfinite(value);
    }

    static bool cttransferfunction_set_table_transform(CTTransferFunctionTableDomain& D, const float* values)
    {
        if (values[4] != 0.f && values[4] != 1.f)
            return false;
        D.OpacityScale = values[0];
        D.ShiftHU = values[1];
        D.Stretch = values[2];
        D.PivotHU = values[3];
        D.MinVisibleHU = values[4] == 1.f ? values[5] : D.MinHU;
        D.MaxVisibleHU = values[4] == 1.f ? values[6] : D.MaxHU;
        return cttransferfunction_table_finite(D.Stretch) && D.Stretch > 0.f &&
            cttransferfunction_table_finite(D.OpacityScale) && D.OpacityScale >= 0.f &&
            cttransferfunction_table_finite((D.MinHU - D.ShiftHU - D.PivotHU) / D.Stretch + D.PivotHU) &&
            cttransferfunction_table_finite((D.MaxHU - D.ShiftHU - D.PivotHU) / D.Stretch + D.PivotHU) &&
            cttransferfunction_table_finite(D.MinVisibleHU) && cttransferfunction_table_finite(D.MaxVisibleHU) && D.MinVisibleHU <= D.MaxVisibleHU;
    }

    static bool cttransferfunction_unit_value(float Value)
    {
        return Value >= 0.f && Value <= 1.f;
    }

    template<typename Point>
    static bool cttransferfunction_valid_curve(const Point* Points, int Count)
    {
        for (int I = 0; I < Count; ++I)
        {
            const Point& P = Points[I];
            if (!cttransferfunction_table_finite(P.HU) || !cttransferfunction_unit_value(P.Midpoint) || !cttransferfunction_unit_value(P.Sharpness) ||
                (I && (P.HU <= Points[I - 1].HU || !cttransferfunction_table_finite(P.HU - Points[I - 1].HU))))
                return false;
        }
        return true;
    }

    // Read individual fields independently of the in-memory struct layout.
    static bool cttransferfunction_set_curves(CTTransferFunctionCurves& S, const float* Colors, const float* Opacities)
    {
        if (S.ColorCount < 2 || S.ColorCount > S.MaxPoints || S.OpacityCount < 2 || S.OpacityCount > S.MaxPoints)
            return false;
        for (int I = 0; I < S.ColorCount; ++I)
        {
            if (Colors)
            {
                const float* P = Colors + 6 * I;
                S.Colors[I] = {P[0], P[1], P[2], P[3], P[4], P[5]};
            }
            const auto& C = S.Colors[I];
            if (!cttransferfunction_unit_value(C.R) || !cttransferfunction_unit_value(C.G) || !cttransferfunction_unit_value(C.B))
                return false;
        }
        for (int I = 0; I < S.OpacityCount; ++I)
        {
            if (Opacities)
            {
                const float* P = Opacities + 4 * I;
                S.Opacities[I] = {P[0], P[1], P[2], P[3]};
            }
            if (!cttransferfunction_unit_value(S.Opacities[I].Opacity))
                return false;
        }
        return cttransferfunction_valid_curve(S.Colors, S.ColorCount) && cttransferfunction_valid_curve(S.Opacities, S.OpacityCount);
    }

    // Parameters 0 through 9 are shared. Dynamic values override 3 through 9.
    static bool cttransferfunction_load_table_domain(const ParamDict& pd, CTTransferFunctionTableDomain& D)
    {
        bool threshold;
        if (!cttransferfunction_param_bool(pd, 7, threshold))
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
            std::isfinite(D.MaxHU - D.MinHU) && cttransferfunction_set_table_transform(D, values);
    }

    CTTransferFunction_cuda::CTTransferFunction_cuda()
    {
        one_blob_only = false;
        support_inplace = false;
        support_cuda = true;
    }

    int CTTransferFunction_cuda::load_param(const ParamDict& pd)
    {
        constexpr int Max = CTTransferFunctionCurves::MaxPoints;
        float colors[6 * Max], opacities[4 * Max];
        int nc = 0, na = 0;
        if (!cttransferfunction_dynamic_param(pd, dynamic_params) || !cttransferfunction_load_table_domain(pd, domain) ||
            !cttransferfunction_param_array(pd, 10, colors, 6 * Max, nc) || nc % 6 != 0 ||
            !cttransferfunction_param_array(pd, 11, opacities, 4 * Max, na) || na % 4 != 0)
            return -1;
        curves = CTTransferFunctionCurves{};
        if (pd.type(10))
            curves.ColorCount = nc / 6;
        if (pd.type(11))
            curves.OpacityCount = na / 4;
        return cttransferfunction_set_curves(curves, nc ? colors : nullptr, na ? opacities : nullptr) ? 0 : -1;
    }

    int CTTransferFunction_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
        CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA CTTransferFunction forward  size=%d colors=%d opacities=%d dynamic=%d", domain.Size, curves.ColorCount, curves.OpacityCount, dynamic_params);
        if (input_blobs.size() != (dynamic_params ? 1u : 0u))
            return cttransferfunction_forward_error("unexpected input count");

        CudaAllocator* allocator = nullptr;
        const int status = cttransferfunction_validate(input_blobs, output_blobs, cmd, opt, allocator);
        if (status != 0)
            return status;

        // Use static curves unless the input supplies both complete sets of control points.
        const bool replace = dynamic_params && input_blobs[0].w != 7;
        const int count = replace ? 7 + 6 * curves.ColorCount + 4 * curves.OpacityCount : 7;
        if (dynamic_params && !cttransferfunction_param_shape(input_blobs[0], count))
            return cttransferfunction_forward_error("invalid table domain or curve parameter count");

        CudaMat& output_blob = output_blobs[0];
        output_blob.create(4, domain.Size, sizeof(float), allocator);
        const int output_status = cttransferfunction_check_output(output_blob);
        if (output_status != 0)
            return output_status;

        const int ret = cttransferfunction_cuda(output_blob, domain, curves,
            dynamic_params ? cttransferfunction_param_data(input_blobs[0]) : nullptr, replace, cmd, opt);
        return cttransferfunction_finish_forward(ret, output_blob);
    }

} // namespace ncnn

#endif // NCNN_CUDA
