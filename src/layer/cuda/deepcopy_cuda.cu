// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "deepcopy_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>

namespace ncnn {

    int deepcopy_cuda(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA DeepCopy forward failed  get_stream returned %d", ret);
            return ret;
        }

        cudaError_t err;
        if (input_blob.cstep == output_blob.cstep && input_blob.refcount && output_blob.refcount)
        {
            const size_t bytes = input_blob.cstep * input_blob.c * input_blob.elemsize;
            err = cudaMemcpyAsync(output_blob.gpu_data, input_blob.gpu_data, bytes, cudaMemcpyDeviceToDevice, stream);
        }
        else
        {
            const size_t width_bytes = (size_t)input_blob.w * input_blob.h * input_blob.d * input_blob.elemsize;
            const size_t src_pitch = input_blob.cstep * input_blob.elemsize;
            const size_t dst_pitch = output_blob.cstep * output_blob.elemsize;
            err = cudaMemcpy2DAsync(output_blob.gpu_data, dst_pitch, input_blob.gpu_data, src_pitch,
                                   width_bytes, input_blob.c, cudaMemcpyDeviceToDevice, stream);
        }

        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA DeepCopy forward failed  device copy failed  %s", cudaGetErrorString(err));
            return -1;
        }

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
