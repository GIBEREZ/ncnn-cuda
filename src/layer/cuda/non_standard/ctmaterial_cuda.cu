// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctmaterial_cuda.h"

#if NCNN_CUDA

#include "command.h"
#include <cuda_runtime.h>

namespace ncnn {

    // Reserve a quiet NaN payload for invalid parameters in all output elements.
    // Downstream CT layers can check the first element without rejecting ordinary NaNs.
    static constexpr unsigned int CTMaterialParamErrorBits = 0x7fc04354u;

    static __device__ inline float ctmaterial_invalid_value()
    {
        return __uint_as_float(CTMaterialParamErrorBits);
    }

    static __device__ inline bool ctmaterial_invalid_input(const float* data)
    {
        return data && __float_as_uint(data[0]) == CTMaterialParamErrorBits;
    }

    static __device__ inline bool ctmaterial_finite_params(const float* values, int count)
    {
        for (int i = 0; i < count; ++i)
            if (!isfinite(values[i]))
                return false;
        return true;
    }

    static __device__ inline float ctmaterial_light_dot(float3 A, float3 B)
    {
        return A.x * B.x + A.y * B.y + A.z * B.z;
    }

    static __device__ inline float3 ctmaterial_unit_vector(float3 V)
    {
        const float Length2 = ctmaterial_light_dot(V, V);
        if (!(Length2 > 0.f && isfinite(Length2)))
            return make_float3(0.f, 0.f, 0.f);
        const float Inv = rsqrtf(Length2);
        return make_float3(V.x * Inv, V.y * Inv, V.z * Inv);
    }

    // Two-sided Blinn-Phong returns a color multiplier and additive white highlight.
    static __device__ inline float2 ctmaterial_evaluate(const CTMaterialSettings& S, float3 Gradient, float3 RayDir,
        const float* LightDirection = nullptr)
    {
        const float3 V = ctmaterial_unit_vector(make_float3(-RayDir.x, -RayDir.y, -RayDir.z));
        float3 N = ctmaterial_unit_vector(Gradient);
        if (ctmaterial_light_dot(N, V) < 0.f)
            N = make_float3(-N.x, -N.y, -N.z);
        const float* D = LightDirection ? LightDirection : S.LightDirection;
        const float3 Light = make_float3(D[0], D[1], D[2]);
        const float3 L = ctmaterial_light_dot(Light, Light) > 0.f ? ctmaterial_unit_vector(Light) : V;
        const float Cosine = __saturatef(ctmaterial_light_dot(N, L));
        if (Cosine == 0.f)
            return make_float2(S.Ambient, 0.f);
        const float3 H = ctmaterial_unit_vector(make_float3(V.x + L.x, V.y + L.y, V.z + L.z));
        const float Highlight = S.Specular * powf(__saturatef(ctmaterial_light_dot(N, H)), S.SpecularPower);
        return make_float2(fmaf(S.Diffuse, Cosine, S.Ambient), Highlight);
    }

    static __global__ void ctmaterial_kernel(const float* G, int Count, int Stride,
        const __grid_constant__ CTMaterialSettings Settings, float3 RayDir, const float* Directions,
        float* Output, int OutputStride)
    {
        const int I = blockIdx.x * blockDim.x + threadIdx.x;
        if (I >= Count)
            return;
        if (ctmaterial_invalid_input(G))
        {
            Output[I] = Output[I + OutputStride] = ctmaterial_invalid_value();
            return;
        }
        if (Directions)
        {
            RayDir = make_float3(Directions[3], Directions[4], Directions[5]);
            const float Length2 = ctmaterial_light_dot(RayDir, RayDir);
            if (!ctmaterial_finite_params(Directions, 6) || !isfinite(Length2) || Length2 <= 0.f)
            {
                Output[I] = Output[I + OutputStride] = ctmaterial_invalid_value();
                return;
            }
        }
        const float3 Gradient = make_float3(G[I], G[I + Stride], G[I + 2 * Stride]);
        const float2 material_params = ctmaterial_evaluate(Settings, Gradient, RayDir, Directions);
        Output[I] = material_params.x;
        Output[I + OutputStride] = material_params.y;
    }

    int ctmaterial_cuda(const CudaMat& input_blob, CudaMat& output_blob, const CTMaterialSettings& settings,
        CTMaterialVector direction, const float* directions, CudaCompute& cmd, const Option& /*opt*/)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTMaterial forward failed  get_stream returned %d", ret);
            return ret;
        }

        const int count = input_blob.w * input_blob.h * input_blob.d;
        const int threads_per_block = 256;
        const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
        ctmaterial_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<const float*>(input_blob.gpu_data),
            count, static_cast<int>(input_blob.cstep), settings, make_float3(direction.X, direction.Y, direction.Z), directions,
            static_cast<float*>(output_blob.gpu_data), static_cast<int>(output_blob.cstep));

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTMaterial forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -2;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
