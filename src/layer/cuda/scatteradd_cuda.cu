// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "scatteradd_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ncnn {

    template<bool bf16>
    struct ScatterAddStorage16
    {
        unsigned short bits;

        __device__ operator float() const
        {
            return bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
        }

        __device__ void operator=(float value)
        {
            // Use NCNN's BF16 rounding rule, including halfway values.
            bits = bf16 ? (unsigned short)((__float_as_uint(value) + 0x8000u) >> 16) : __half_as_ushort(__float2half_rn(value));
        }
    };

    struct ScatterAddLayout
    {
        int w, h, cstep;

        __device__ int offset(int x, int y, int z, int q) const
        {
            return q * cstep + (z * h + y) * w + x;
        }
    };

    template<typename From, typename To>
    __global__ static void scatteradd_convert_kernel(const From* input, To* output, int count, int plane, int input_step, int output_step)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const int q = i / plane;
        const int inner = i % plane;
        output[q * output_step + inner] = input[q * input_step + inner];
    }

    template<typename T>
    __global__ static void scatteradd_kernel(const int* indices, const T* src, float* sums, int count, int plane,
                                             ScatterAddLayout index_layout, ScatterAddLayout src_layout, ScatterAddLayout dst_layout,
                                             int slot, int extent)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const int q = i / plane;
        const int inner = i % plane;
        int target = indices[q * index_layout.cstep + inner];
        // Wrap negative indices once. Ignore out-of-range updates without a host readback.
        if (target < 0)
            target += extent;
        if ((unsigned int)target >= (unsigned int)extent)
            return;

        const int x = inner % index_layout.w;
        const int row = inner / index_layout.w;
        const int y = row % index_layout.h;
        const int z = row / index_layout.h;
        const int from = src_layout.offset(x, y, z, q);
        const int to = dst_layout.offset(slot == 0 ? target : x, slot == 1 ? target : y,
                                         slot == 2 ? target : z, slot == 3 ? target : q);
        // Several updates can share a target. Keep every addition in FP32.
        atomicAdd(sums + to, (float)src[from]);
    }

    static int scatteradd_check_cuda(cudaError_t err, const char* operation)
    {
        if (err == cudaSuccess)
            return 0;

        NCNN_LOGE("  *  CUDA ScatterAdd forward failed  %s  %s", operation, cudaGetErrorString(err));
        return -1;
    }

    template<typename From, typename To>
    static int scatteradd_convert(const From* input, To* output, int count, int plane, int input_step, int output_step, cudaStream_t stream)
    {
        const int threads_per_block = 256;
        const int blocks_per_grid = (count - 1) / threads_per_block + 1;
        scatteradd_convert_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            input, output, count, plane, input_step, output_step);
        return scatteradd_check_cuda(cudaGetLastError(), "storage conversion kernel launch failed");
    }

    template<typename T>
    static int scatteradd_dispatch(const std::vector<CudaMat>& input_blobs, CudaMat& output_blob, int slot, CudaMat& workspace, cudaStream_t stream)
    {
        const CudaMat& data = input_blobs[0];
        const CudaMat& indices = input_blobs[1];
        const CudaMat& src = input_blobs[2];
        const int sizes[] = {data.w, data.h, data.d, data.c};
        const int plane = data.w * data.h * data.d;
        const int step = sizeof(T) == 4 ? (int)output_blob.cstep : plane;
        float* sums = static_cast<float*>(sizeof(T) == 4 ? output_blob.gpu_data : workspace.gpu_data);

        if constexpr (sizeof(T) == 4)
        {
            const cudaError_t err = cudaMemcpy2DAsync(sums, output_blob.cstep * sizeof(float), data.gpu_data, data.cstep * sizeof(float),
                                                      plane * sizeof(float), data.c, cudaMemcpyDeviceToDevice, stream);
            if (scatteradd_check_cuda(err, "data copy failed") != 0)
                return -1;
        }
        else
        {
            const int ret = scatteradd_convert(static_cast<const T*>(data.gpu_data), sums, plane * data.c, plane, (int)data.cstep, step, stream);
            if (ret != 0)
                return ret;
        }

        const int index_plane = indices.w * indices.h * indices.d;
        const int updates = index_plane * indices.c;
        const int threads_per_block = 256;
        const int blocks_per_grid = (updates - 1) / threads_per_block + 1;
        const ScatterAddLayout index_layout = {indices.w, indices.h, (int)indices.cstep};
        const ScatterAddLayout src_layout = {src.w, src.h, (int)src.cstep};
        const ScatterAddLayout dst_layout = {data.w, data.h, step};
        scatteradd_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<const int*>(indices.gpu_data), static_cast<const T*>(src.gpu_data), sums, updates, index_plane,
            index_layout, src_layout, dst_layout, slot, sizes[slot]);
        if (scatteradd_check_cuda(cudaGetLastError(), "scatter kernel launch failed") != 0)
            return -1;

        if constexpr (sizeof(T) == 2)
            return scatteradd_convert(sums, static_cast<T*>(output_blob.gpu_data), plane * data.c, plane, step, (int)output_blob.cstep, stream);
        return 0;
    }

    int scatteradd_cuda(const std::vector<CudaMat>& input_blobs, CudaMat& output_blob, int slot, CudaMat& workspace, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA ScatterAdd forward failed  get_stream returned %d", ret);
            return ret;
        }

        if (input_blobs[0].elemsize == 4u)
            return scatteradd_dispatch<float>(input_blobs, output_blob, slot, workspace, stream);
        if (opt.use_bf16_storage)
            return scatteradd_dispatch<ScatterAddStorage16<true> >(input_blobs, output_blob, slot, workspace, stream);
        return scatteradd_dispatch<ScatterAddStorage16<false> >(input_blobs, output_blob, slot, workspace, stream);
    }

} // namespace ncnn

#endif // NCNN_CUDA
