// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctpreset_cuda.h"

#if NCNN_CUDA

#include "command.h"
#include <cuda_runtime.h>
#include <new>
#include <type_traits>

namespace ncnn {

    // Reserve a quiet NaN payload for invalid parameters in all output elements.
    // Downstream CT layers can check the first element without rejecting ordinary NaNs.
    static constexpr unsigned int CTPresetParamErrorBits = 0x7fc04354u;

    static __device__ inline float ctpreset_invalid_value()
    {
        return __uint_as_float(CTPresetParamErrorBits);
    }

    static __device__ inline bool ctpreset_finite_params(const float* values, int count)
    {
        for (int i = 0; i < count; ++i)
            if (!isfinite(values[i]))
                return false;
        return true;
    }

    // Parameter structs have default member initializers. Construct one shared copy
    // per block before applying dynamic overrides and synchronizing the readers.
    template<class T>
    struct CTPresetSharedParams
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
    static __device__ inline bool ctpreset_table_finite(float value)
    {
        return isfinite(value);
    }

    static __device__ inline bool ctpreset_set_table_transform(CTPresetTableDomain& D, const float* values)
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

    static __device__ inline float4 ctpreset_invalid_table_color()
    {
        const float value = ctpreset_invalid_value();
        return make_float4(value, value, value, value);
    }

    static __device__ inline float ctpreset_map_table_index(const CTPresetTableDomain& D, int Index, float& Scale)
    {
        const float Step = (D.MaxHU - D.MinHU) / (D.Size - 1);
        const float HU = Index == D.Size - 1 ? D.MaxHU : fmaf(float(Index), Step, D.MinHU);
        Scale = HU >= D.MinVisibleHU && HU <= D.MaxVisibleHU ? D.OpacityScale : 0.f;
        return (HU - D.ShiftHU - D.PivotHU) / D.Stretch + D.PivotHU;
    }

    static __device__ float ctpreset_ramp(float X, float Low, float High)
    {
        const float T = __saturatef((X - Low) / (High - Low));
        return T * T * (3.f - 2.f * T);
    }

    // These smooth HU curves are display presets for research demonstrations.
    static __global__ void ctpreset_kernel(const CTPresetTableDomain Domain, CTPresetType Preset,
        const float* Params, float4* Output)
    {
        __shared__ CTPresetSharedParams<CTPresetTableDomain> SharedDomain;
        __shared__ CTPresetType SharedPreset;
        __shared__ bool Valid;
        if (Params)
        {
            if (threadIdx.x == 0)
            {
                auto& D = SharedDomain.init(Domain);
                const float Id = Params[7];
                Valid = ctpreset_finite_params(Params, 8) && ctpreset_set_table_transform(D, Params) &&
                    Id >= 0.f && Id <= static_cast<float>(CTPresetType::Air) && truncf(Id) == Id;
                if (Valid)
                    SharedPreset = static_cast<CTPresetType>(static_cast<int>(Id));
            }
            __syncthreads();
        }
        const int I = blockIdx.x * blockDim.x + threadIdx.x;
        if (I >= Domain.Size)
            return;
        if (Params && !Valid)
        {
            Output[I] = ctpreset_invalid_table_color();
            return;
        }
        float Scale;
        const float X = ctpreset_map_table_index(Params ? SharedDomain.get() : Domain, I, Scale);
        float4 Color{};
        switch (Params ? SharedPreset : Preset)
        {
        case CTPresetType::Bone:
        {
            const float T = ctpreset_ramp(X, 150.f, 1100.f);
            Color = make_float4(0.65f + 0.35f * T, 0.35f + 0.62f * T, 0.2f + 0.7f * T, 0.9f * T);
            break;
        }
        case CTPresetType::SoftTissue:
        {
            const float T = ctpreset_ramp(X, -150.f, 120.f);
            Color = make_float4(0.6f + 0.4f * T, 0.24f + 0.38f * T, 0.2f + 0.3f * T,
                0.12f * T * (1.f - ctpreset_ramp(X, 120.f, 280.f)));
            break;
        }
        case CTPresetType::Lung:
        {
            const float T = ctpreset_ramp(X, -990.f, -450.f);
            Color = make_float4(0.3f + 0.65f * T, 0.45f + 0.35f * T, 0.95f,
                0.08f * T * (1.f - ctpreset_ramp(X, -450.f, -150.f)));
            break;
        }
        case CTPresetType::Fat:
            Color = make_float4(1.f, 0.76f, 0.28f, 0.12f * ctpreset_ramp(X, -220.f, -120.f) * (1.f - ctpreset_ramp(X, -90.f, -20.f)));
            break;
        case CTPresetType::Air:
            Color = make_float4(0.5f, 0.8f, 1.f, 0.02f * (1.f - ctpreset_ramp(X, -1000.f, -880.f)));
            break;
        }
        Color.w = __saturatef(Color.w * Scale);
        Output[I] = Color;
    }

    int ctpreset_cuda(CudaMat& output_blob, const CTPresetTableDomain& domain, CTPresetType preset,
        const float* params, CudaCompute& cmd, const Option& /*opt*/)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTPreset forward failed  get_stream returned %d", ret);
            return ret;
        }

        const int threads_per_block = 128;
        const int blocks_per_grid = (domain.Size - 1) / threads_per_block + 1;
        ctpreset_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            domain, preset, params, static_cast<float4*>(output_blob.gpu_data));

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTPreset forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -2;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
