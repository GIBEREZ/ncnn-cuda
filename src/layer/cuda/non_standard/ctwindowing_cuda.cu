// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctwindowing_cuda.h"

#if NCNN_CUDA

#include "command.h"
#include <cuda_runtime.h>

namespace ncnn {

    // Reserve a quiet NaN payload for invalid parameters in all output elements.
    // Downstream CT layers can check the first element without rejecting ordinary NaNs.
    static constexpr unsigned int CTWindowingParamErrorBits = 0x7fc04354u;

    static __device__ inline float ctwindowing_invalid_value()
    {
        return __uint_as_float(CTWindowingParamErrorBits);
    }

    static __device__ inline bool ctwindowing_invalid_input(const float* data)
    {
        return data && __float_as_uint(data[0]) == CTWindowingParamErrorBits;
    }

    static __global__ void ctwindowing_kernel(const float* HU, int Count, float Width, float Level,
        bool Linear, const float* Params, float* Output)
    {
        const int I = blockIdx.x * blockDim.x + threadIdx.x;
        if (I >= Count)
            return;
        if (Params)
        {
            Width = Params[0];
            Level = Params[1];
            if (!isfinite(Width) || !isfinite(Level) || (Linear ? Width < 1.f : Width <= 0.f))
            {
                Output[I] = ctwindowing_invalid_value();
                return;
            }
        }
        // DICOM LINEAR shifts the level by half a unit and reduces the width by one.
        if (Linear)
        {
            Level -= 0.5f;
            Width -= 1.f;
        }
        const float Value = HU[I];
        if (ctwindowing_invalid_input(HU))
        {
            Output[I] = ctwindowing_invalid_value();
            return;
        }
        const float Normalized = Width == 0.f ? float(Value > Level) : __saturatef((Value - Level) / Width + 0.5f);
        Output[I] = isfinite(Value) ? Normalized : 0.f;
    }

    int ctwindowing_cuda(const CudaMat& input_blob, CudaMat& output_blob, float width, float level,
        bool dicom_linear, const float* params, CudaCompute& cmd, const Option& /*opt*/)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTWindowing forward failed  get_stream returned %d", ret);
            return ret;
        }

        const int count = input_blob.w * input_blob.h * input_blob.d;
        const int threads_per_block = 256;
        const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
        ctwindowing_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<const float*>(input_blob.gpu_data), count, width, level, dicom_linear, params,
            static_cast<float*>(output_blob.gpu_data));

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTWindowing forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -2;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
