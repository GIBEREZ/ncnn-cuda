// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctclipping_cuda.h"

#if NCNN_CUDA

#include "command.h"
#include <cuda_runtime.h>
#include <new>
#include <type_traits>

namespace ncnn {

    static __device__ inline bool ctclipping_spatial_finite(float value)
    {
        return isfinite(value);
    }

    static __device__ inline bool ctclipping_finite(CTClippingVector V)
    {
        return ctclipping_spatial_finite(V.X) && ctclipping_spatial_finite(V.Y) && ctclipping_spatial_finite(V.Z);
    }

    static __device__ inline bool ctclipping_valid_planes(const CTClippingSettings& S)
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
    static __device__ inline bool ctclipping_set_clip(const float* values, int count, CTClippingVector& lo, CTClippingVector& hi,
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

    // Reserve a quiet NaN payload for invalid parameters in all output elements.
    // Downstream CT layers can check the first element without rejecting ordinary NaNs.
    static constexpr unsigned int CTClippingParamErrorBits = 0x7fc04354u;

    static __device__ inline float ctclipping_invalid_value()
    {
        return __uint_as_float(CTClippingParamErrorBits);
    }

    static __device__ inline bool ctclipping_invalid_input(const float* data)
    {
        return data && __float_as_uint(data[0]) == CTClippingParamErrorBits;
    }

    // Parameter structs have default member initializers. Construct one shared copy
    // per block before applying dynamic overrides and synchronizing the readers.
    template<class T>
    struct CTClippingSharedParams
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

    static __device__ inline float ctclipping_dot(CTClippingVector A, CTClippingVector B)
    {
        return A.X * B.X + A.Y * B.Y + A.Z * B.Z;
    }

    // Clip voxel centers while preserving the grid dimensions and spacing.
    static __global__ void ctclipping_kernel(const float* Volume, int W, int H, int D, CTClippingVector Spacing,
        CTClippingVector Lo, CTClippingVector Hi, const __grid_constant__ CTClippingSettings Defaults,
        const float* Params, int ParamCount, float* Output)
    {
        __shared__ CTClippingSharedParams<CTClippingSettings> Shared;
        __shared__ CTClippingVector ClipMin, ClipMax;
        __shared__ bool Valid;
        if (Params)
        {
            if (threadIdx.x == 0)
                Valid = ctclipping_set_clip(Params, ParamCount, ClipMin, ClipMax, Shared.init(Defaults));
            __syncthreads();
        }
        const int I = blockIdx.x * blockDim.x + threadIdx.x;
        if (I >= W * H * D)
            return;
        if ((Params && !Valid) || ctclipping_invalid_input(Volume))
        {
            Output[I] = ctclipping_invalid_value();
            return;
        }
        if (Params)
        {
            Lo = ClipMin;
            Hi = ClipMax;
        }

        const auto& S = Params ? Shared.get() : Defaults;
        const int X = I % W, Y = I / W % H, Z = I / (W * H);
        bool Keep = X + 0.5f >= Lo.X * W && X + 0.5f <= Hi.X * W &&
            Y + 0.5f >= Lo.Y * H && Y + 0.5f <= Hi.Y * H && Z + 0.5f >= Lo.Z * D && Z + 0.5f <= Hi.Z * D;
        const CTClippingVector P{X * Spacing.X, Y * Spacing.Y, Z * Spacing.Z};
        for (int J = 0; Keep && J < S.PlaneCount; ++J)
            Keep = ctclipping_dot(S.Planes[J].Normal, P) >= S.Planes[J].OffsetMm;
        Output[I] = Keep ? Volume[I] : S.FillHU;
    }

    int ctclipping_cuda(const CudaMat& input_blob, CudaMat& output_blob, CTClippingVector spacing,
        CTClippingVector lo, CTClippingVector hi, const CTClippingSettings& spatial,
        const float* params, int param_count, CudaCompute& cmd, const Option& /*opt*/)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTClipping forward failed  get_stream returned %d", ret);
            return ret;
        }

        const int count = input_blob.w * input_blob.h * input_blob.d;
        const int threads_per_block = 256;
        const int blocks_per_grid = (count - 1) / threads_per_block + 1;
        ctclipping_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<const float*>(input_blob.gpu_data),
            input_blob.w, input_blob.h, input_blob.d, spacing, lo, hi, spatial, params, param_count,
            static_cast<float*>(output_blob.gpu_data));

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTClipping forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -2;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
