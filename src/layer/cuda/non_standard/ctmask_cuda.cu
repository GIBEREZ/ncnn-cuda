// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctmask_cuda.h"

#if NCNN_CUDA

#include "command.h"
#include <cuda_runtime.h>

namespace ncnn {

    // Reserve a quiet NaN payload for invalid parameters in all output elements.
    // Downstream CT layers can check the first element without rejecting ordinary NaNs.
    static constexpr unsigned int CTMaskParamErrorBits = 0x7fc04354u;

    static __device__ inline float ctmask_invalid_value()
    {
        return __uint_as_float(CTMaskParamErrorBits);
    }

    static __device__ inline bool ctmask_invalid_input(const float* data)
    {
        return data && __float_as_uint(data[0]) == CTMaskParamErrorBits;
    }

    static __device__ inline bool ctmask_valid_flag(float value)
    {
        return value == 0.f || value == 1.f;
    }

    static __global__ void ctmask_kernel(const float* Volume, const float* Mask, int Count, float Threshold,
        bool Invert, float FillHU, const float* Params, float* Output)
    {
        const int I = blockIdx.x * blockDim.x + threadIdx.x;
        if (I >= Count)
            return;
        if (ctmask_invalid_input(Volume) || ctmask_invalid_input(Mask))
        {
            Output[I] = ctmask_invalid_value();
            return;
        }
        if (Params)
        {
            if (!isfinite(Params[0]) || !ctmask_valid_flag(Params[1]))
            {
                Output[I] = ctmask_invalid_value();
                return;
            }
            Threshold = Params[0];
            Invert = Params[1] != 0.f;
        }
        const bool Keep = isfinite(Mask[I]) && ((Mask[I] >= Threshold) != Invert);
        Output[I] = Keep ? Volume[I] : FillHU;
    }

    int ctmask_cuda(const CudaMat& volume, const CudaMat& mask, CudaMat& output_blob,
        float threshold, bool invert, float fill_hu, const float* params, CudaCompute& cmd, const Option& /*opt*/)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTMask forward failed  get_stream returned %d", ret);
            return ret;
        }

        const int count = volume.w * volume.h * volume.d;
        const int threads_per_block = 256;
        const int blocks_per_grid = (count - 1) / threads_per_block + 1;
        ctmask_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(static_cast<const float*>(volume.gpu_data),
            static_cast<const float*>(mask.gpu_data), count, threshold, invert, fill_hu, params,
            static_cast<float*>(output_blob.gpu_data));

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTMask forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -2;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
