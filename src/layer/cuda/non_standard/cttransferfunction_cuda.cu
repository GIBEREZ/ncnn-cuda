// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "cttransferfunction_cuda.h"

#if NCNN_CUDA

#include "command.h"
#include <cuda_runtime.h>
#include <new>
#include <type_traits>

namespace ncnn {

    // Reserve a quiet NaN payload for invalid parameters in all output elements.
    // Downstream CT layers can check the first element without rejecting ordinary NaNs.
    static constexpr unsigned int CTTransferFunctionParamErrorBits = 0x7fc04354u;

    static __device__ inline float cttransferfunction_invalid_value()
    {
        return __uint_as_float(CTTransferFunctionParamErrorBits);
    }

    static __device__ inline bool cttransferfunction_finite_params(const float* values, int count)
    {
        for (int i = 0; i < count; ++i)
            if (!isfinite(values[i]))
                return false;
        return true;
    }

    // Parameter structs have default member initializers. Construct one shared copy
    // per block before applying dynamic overrides and synchronizing the readers.
    template<class T>
    struct CTTransferFunctionSharedParams
    {
        static_assert(std::is_trivially_copyable_v<T>);
        alignas(T) unsigned char storage[sizeof(T)];

        __device__ T& init(const T& defaults)
        {
            return *(::new (static_cast<void*>(storage)) T(defaults));
        }

        __device__ const T& get() const
        {
            return *reinterpret_cast<const T*>(storage);
        }
    };

    // Use the same validation for static host parameters and dynamic device parameters.
    static __device__ inline bool cttransferfunction_table_finite(float value)
    {
        return isfinite(value);
    }

    static __device__ inline bool cttransferfunction_set_table_transform(CTTransferFunctionTableDomain& D, const float* values)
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

    static __device__ inline bool cttransferfunction_unit_value(float Value)
    {
        return Value >= 0.f && Value <= 1.f;
    }

    template<typename Point>
    static __device__ inline bool cttransferfunction_valid_curve(const Point* Points, int Count)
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
    static __device__ inline bool cttransferfunction_set_curves(CTTransferFunctionCurves& S, const float* Colors, const float* Opacities)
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

    static __device__ inline float4 cttransferfunction_invalid_table_color()
    {
        const float value = cttransferfunction_invalid_value();
        return make_float4(value, value, value, value);
    }

    static __device__ inline float cttransferfunction_map_table_index(const CTTransferFunctionTableDomain& D, int Index, float& Scale)
    {
        const float Step = (D.MaxHU - D.MinHU) / (D.Size - 1);
        const float HU = Index == D.Size - 1 ? D.MaxHU : fmaf(float(Index), Step, D.MinHU);
        Scale = HU >= D.MinVisibleHU && HU <= D.MaxVisibleHU ? D.OpacityScale : 0.f;
        return (HU - D.ShiftHU - D.PivotHU) / D.Stretch + D.PivotHU;
    }

    // Map the midpoint to 0.5 before interpolating from a linear ramp to a step.
    template<class Point>
    static __device__ int cttransferfunction_segment(const Point* Points, int Count, float HU, float& T)
    {
        int I = 0;
        while (I + 2 < Count && HU >= Points[I + 1].HU)
            ++I;
        const Point& A = Points[I];
        const float X = __saturatef((HU - A.HU) / (Points[I + 1].HU - A.HU));
        const float Mid = fminf(0.99999f, fmaxf(0.00001f, A.Midpoint));
        T = X < Mid ? 0.5f * X / Mid : 0.5f * (1.f + (X - Mid) / (1.f - Mid));
        const float S = A.Sharpness;
        if (S > 0.99f)
            T = float(T >= 0.5f);
        else if (S >= 0.01f)
        {
            const float Offset = 0.5f * powf(2.f * fminf(T, 1.f - T), 1.f + 10.f * S);
            const float U = T < 0.5f ? Offset : 1.f - Offset;
            T = U + S * U * (1.f - U) * (2.f * U - 1.f);
        }
        return I;
    }

    static __global__ void cttransferfunction_kernel(const __grid_constant__ CTTransferFunctionTableDomain Domain,
        const __grid_constant__ CTTransferFunctionCurves Settings,
        const float* Params, bool ReplaceCurves, float4* Output)
    {
        __shared__ CTTransferFunctionSharedParams<CTTransferFunctionTableDomain> SharedDomain;
        __shared__ CTTransferFunctionSharedParams<CTTransferFunctionCurves> SharedCurves;
        __shared__ bool Valid;
        if (Params)
        {
            // Decode parameters once per block before culling inactive threads.
            if (threadIdx.x == 0)
            {
                auto& D = SharedDomain.init(Domain);
                Valid = cttransferfunction_finite_params(Params, 7) && cttransferfunction_set_table_transform(D, Params);
                if (Valid && ReplaceCurves)
                {
                    auto& S = SharedCurves.init(Settings);
                    Valid = cttransferfunction_set_curves(S, Params + 7, Params + 7 + 6 * S.ColorCount);
                }
            }
            __syncthreads();
        }
        const int I = blockIdx.x * blockDim.x + threadIdx.x;
        if (I >= Domain.Size)
            return;
        if (Params && !Valid)
        {
            Output[I] = cttransferfunction_invalid_table_color();
            return;
        }
        const auto& D = Params ? SharedDomain.get() : Domain;
        const auto& S = Params && ReplaceCurves ? SharedCurves.get() : Settings;
        float Scale, T, U;
        const float HU = cttransferfunction_map_table_index(D, I, Scale);
        const int Color = cttransferfunction_segment(S.Colors, S.ColorCount, HU, T);
        const int Alpha = cttransferfunction_segment(S.Opacities, S.OpacityCount, HU, U);
        const auto& A = S.Colors[Color];
        const auto& B = S.Colors[Color + 1];
        const float O = S.Opacities[Alpha].Opacity;
        const float Opacity = fmaf(U, S.Opacities[Alpha + 1].Opacity - O, O);
        Output[I] = make_float4(fmaf(T, B.R - A.R, A.R), fmaf(T, B.G - A.G, A.G),
            fmaf(T, B.B - A.B, A.B), __saturatef(Scale * Opacity));
    }

    int cttransferfunction_cuda(CudaMat& output_blob, const CTTransferFunctionTableDomain& domain, const CTTransferFunctionCurves& settings,
        const float* params, bool replace_curves, CudaCompute& cmd, const Option& /*opt*/)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTTransferFunction forward failed  get_stream returned %d", ret);
            return ret;
        }

        const int threads_per_block = 128;
        const int blocks_per_grid = (domain.Size - 1) / threads_per_block + 1;
        cttransferfunction_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            domain, settings, params, replace_curves, static_cast<float4*>(output_blob.gpu_data));

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTTransferFunction forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -2;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
