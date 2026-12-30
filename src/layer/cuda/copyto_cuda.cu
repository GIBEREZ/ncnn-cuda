// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "copyto_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>

namespace ncnn {

    // Assign the destination once, including the untouched rows outside the patch.
    template<typename T>
    static __global__ void copyto_kernel(const T* base, const T* patch, T* dst, int4 shape, int4 region, int4 origin,
                                         int base_step, int patch_step, int out_step)
    {
        const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
        const int plane = shape.x * shape.y * shape.z;
        if (i >= plane * shape.w)
            return;

        const int q = i / plane;
        const int pos = i % plane;
        const int x = pos % shape.x - origin.x;
        const int y = pos / shape.x % shape.y - origin.y;
        const int z = pos / (shape.x * shape.y) - origin.z;
        const int c = q - origin.w;
        const bool inside = (unsigned)x < region.x && (unsigned)y < region.y && (unsigned)z < region.z && (unsigned)c < region.w;
        dst[q * out_step + pos] = inside ? patch[c * patch_step + (z * region.y + y) * region.x + x] : base[q * base_step + pos];
    }

    template<typename T>
    static __global__ void copyto_rows_kernel(const T* base, const T* patch, T* dst, int4 shape, int4 region, int4 origin,
                                              size_t base_step, size_t patch_step, size_t out_step)
    {
        const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
        const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= shape.x || y >= shape.y)
            return;
        const unsigned int q = shape.z == 1 ? blockIdx.z : blockIdx.z / shape.z;
        const unsigned int z = blockIdx.z - q * shape.z;
        const unsigned int pos = (z * shape.y + y) * shape.x + x;
        const unsigned int px = x - origin.x;
        const unsigned int py = y - origin.y;
        const unsigned int pz = z - origin.z;
        const unsigned int pq = q - origin.w;
        const bool inside = px < region.x && py < region.y && pz < region.z && pq < region.w;
        dst[q * out_step + pos] = inside ? patch[pq * patch_step + (pz * region.y + py) * region.x + px] : base[q * base_step + pos];
    }

    template<typename V, int lanes>
    static void copyto_rows(const CudaMat& input_blob, const CudaMat& source, CudaMat& output_blob,
                            int4 shape, int4 region, int4 origin, cudaStream_t stream)
    {
        shape.x /= lanes;
        region.x /= lanes;
        origin.x /= lanes;
        const unsigned int tile = shape.x <= 32 ? 32 : shape.x <= 64 ? 64 : 128;
        const dim3 threads_per_block(tile, 128 / tile);
        const dim3 blocks_per_grid((shape.x + tile - 1) / tile, (shape.y + threads_per_block.y - 1) / threads_per_block.y, shape.z * shape.w);
        copyto_rows_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            (const V*)input_blob.gpu_data, (const V*)source.gpu_data, (V*)output_blob.gpu_data, shape, region, origin,
            input_blob.cstep / lanes, source.cstep / lanes, output_blob.cstep / lanes);
    }

    template<typename T>
    static void copyto_launch(const CudaMat& input_blob, const CudaMat& source, CudaMat& output_blob,
                              int4 shape, int4 region, int4 origin, cudaStream_t stream)
    {
        if (shape.x >= 32 && shape.y <= 65535 && (size_t)shape.z * shape.w <= 65535)
        {
            constexpr int lanes = 16 / sizeof(T);
            if (input_blob.refcount && source.refcount && output_blob.refcount && (shape.x | region.x | origin.x) % lanes == 0)
                copyto_rows<uint4, lanes>(input_blob, source, output_blob, shape, region, origin, stream);
            else
                copyto_rows<T, 1>(input_blob, source, output_blob, shape, region, origin, stream);
            return;
        }
        const unsigned int count = shape.x * shape.y * shape.z * shape.w;
        const unsigned int threads_per_block = 256;
        const unsigned int blocks_per_grid = (count + threads_per_block - 1) / threads_per_block;
        copyto_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            (const T*)input_blob.gpu_data, (const T*)source.gpu_data, (T*)output_blob.gpu_data, shape, region, origin,
            (int)input_blob.cstep, (int)source.cstep, (int)output_blob.cstep);
    }

    int copyto_cuda(const CudaMat& input_blob, const CudaMat& source, CudaMat& output_blob, int x, int y, int z, int q, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CopyTo forward failed  get_stream returned %d", ret);
            return ret;
        }

        const int4 shape = make_int4(input_blob.w, input_blob.h, input_blob.d, input_blob.c);
        const int4 region = make_int4(source.w, source.h, source.d, source.c);
        const int4 origin = make_int4(x, y, z, q);
        if (input_blob.elemsize == 4u)
            copyto_launch<unsigned int>(input_blob, source, output_blob, shape, region, origin, stream);
        else if (input_blob.elemsize == 2u)
            copyto_launch<unsigned short>(input_blob, source, output_blob, shape, region, origin, stream);
        else
            copyto_launch<unsigned char>(input_blob, source, output_blob, shape, region, origin, stream);

        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CopyTo forward failed  kernel launch failed  %s", cudaGetErrorString(status));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
