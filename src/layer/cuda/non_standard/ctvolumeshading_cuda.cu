// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctvolumeshading_cuda.h"

#if NCNN_CUDA

#include "command.h"
#include <cuda_runtime.h>

namespace ncnn {

    // Reserve a quiet NaN payload for invalid parameters in all output elements.
    // Downstream CT layers can check the first element without rejecting ordinary NaNs.
    static constexpr unsigned int CTVolumeShadingParamErrorBits = 0x7fc04354u;

    static __device__ inline float ctvolumeshading_invalid_value()
    {
        return __uint_as_float(CTVolumeShadingParamErrorBits);
    }

    static __device__ inline bool ctvolumeshading_invalid_input(const float* data)
    {
        return data && __float_as_uint(data[0]) == CTVolumeShadingParamErrorBits;
    }

    static __device__ inline float3 ctvolumeshading_shade(float3 Color, float2 material_params)
    {
        return make_float3(__saturatef(fmaf(Color.x, material_params.x, material_params.y)),
                           __saturatef(fmaf(Color.y, material_params.x, material_params.y)),
                           __saturatef(fmaf(Color.z, material_params.x, material_params.y)));
    }

    static __global__ void ctvolumeshading_kernel(const float* colors, int color_stride,
        const float* material, int material_stride, int count, float* output, int output_stride)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const float3 color = make_float3(colors[i], colors[i + color_stride], colors[i + 2 * color_stride]);
        const float2 params = make_float2(material[i], material[i + material_stride]);
        // Preserve the invalid parameter marker through saturation.
        if (ctvolumeshading_invalid_input(colors) || !isfinite(params.x) || !isfinite(params.y))
        {
            for (int channel = 0; channel < 4; ++channel)
                output[i + channel * output_stride] = ctvolumeshading_invalid_value();
            return;
        }
        const float3 lit = ctvolumeshading_shade(color, params);
        output[i] = lit.x;
        output[i + output_stride] = lit.y;
        output[i + 2 * output_stride] = lit.z;
        output[i + 3 * output_stride] = colors[i + 3 * color_stride];
    }

    int ctvolumeshading_cuda(const CudaMat& colors, const CudaMat& material, CudaMat& output_blob, CudaCompute& cmd, const Option& /*opt*/)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTVolumeShading forward failed  get_stream returned %d", ret);
            return ret;
        }

        const int count = colors.w * colors.h * colors.d;
        const int threads_per_block = 256;
        const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
        ctvolumeshading_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<const float*>(colors.gpu_data), static_cast<int>(colors.cstep),
            static_cast<const float*>(material.gpu_data), static_cast<int>(material.cstep),
            count, static_cast<float*>(output_blob.gpu_data), static_cast<int>(output_blob.cstep));

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTVolumeShading forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -2;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
