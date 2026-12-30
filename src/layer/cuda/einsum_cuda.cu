// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "einsum_cuda.h"

#if NCNN_CUDA
#include <cuda_fp16.h>
#include <limits.h>

namespace ncnn {

    struct EinsumBF16
    {
        unsigned short bits;

        __device__ operator float() const
        {
            return __uint_as_float((unsigned int)bits << 16);
        }

        __device__ void operator=(float value)
        {
            bits = (unsigned short)((__float_as_uint(value) + 0x8000u) >> 16);
        }
    };

    struct EinsumOperands
    {
        enum { capacity = 8 };
        EinsumCudaOperand entries[capacity];
    };

    // For long operand lists, stage by-value launch arguments on the same
    // stream. This also works under graph capture without host pointer lifetimes.
    static __global__ void einsum_descriptors_kernel(EinsumOperands batch, EinsumCudaOperand* dst, int count)
    {
        if (threadIdx.x < count)
            dst[threadIdx.x] = batch.entries[threadIdx.x];
    }

    template<typename T>
    static __global__ void einsum_kernel(EinsumCudaShape shape, EinsumOperands batch, const EinsumCudaOperand* external,
                                         int count, T* output, int plane, int cstep, int total)
    {
        const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= total)
            return;

        int coordinate[16] = {};
        int remaining = index;
        for (int d = shape.outputs - 1; d >= 0; --d)
        {
            coordinate[d] = remaining % shape.extent[d];
            remaining /= shape.extent[d];
        }

        // Match the CPU's nested sums without recursion or a product of
        // contraction extents that could overflow a flattened index.
        float partial[16] = {};
        for (;;)
        {
            float value = 1.f;
            for (int b = 0; b < count; ++b)
            {
                const EinsumCudaOperand& op = external ? external[b] : batch.entries[b];
                int offset = 0;
                for (int d = 0; d < shape.dimensions; ++d)
                    offset += op.stride[d] * coordinate[d];
                value *= (float)static_cast<const T*>(op.data)[offset];
            }
            int d = shape.dimensions - 1;
            for (; d >= shape.outputs; --d)
            {
                partial[d] += value;
                if (++coordinate[d] < shape.extent[d])
                    break;
                coordinate[d] = 0;
                value = partial[d];
                partial[d] = 0.f;
            }
            if (d < shape.outputs)
            {
                output[index / plane * cstep + index % plane] = value;
                return;
            }
        }
    }

    // Compact the common one-to-four operand contractions into fixed
    // addressing for the four output axes and up to two nontrivial sums.
    struct EinsumIndex
    {
        const void* data[4];
        int stride[6][4];
        int extent[6];
        int plane, cstep, total;
    };

    static bool compact_einsum(const std::vector<EinsumCudaOperand>& operands, const EinsumCudaShape& shape,
                               const CudaMat& output, EinsumIndex& map)
    {
        if (operands.size() > 4)
            return false;
        map.plane = output.w * output.h * output.d;
        map.cstep = (int)output.cstep;
        map.total = map.plane * output.c;
        for (size_t b = 0; b < operands.size(); ++b)
            map.data[b] = operands[b].data;
        for (int a = 0; a < 6; ++a)
            map.extent[a] = 1;
        int dst = 4 - shape.outputs;
        for (int d = 0; d < shape.dimensions; ++d)
        {
            if (d >= shape.outputs && shape.extent[d] == 1)
                continue;
            if (dst == 6)
                return false;
            map.extent[dst] = shape.extent[d];
            for (size_t b = 0; b < operands.size(); ++b)
                map.stride[dst][b] = operands[b].stride[d];
            ++dst;
        }
        return map.extent[4] <= INT_MAX / map.extent[5];
    }

    template<int Count>
    static __device__ __forceinline__ int einsum_address(const EinsumIndex& map, int index, int (&base)[Count])
    {
        const int out = index / map.plane * map.cstep + index % map.plane;
        #pragma unroll
        for (int b = 0; b < Count; ++b)
            base[b] = 0;
        #pragma unroll
        for (int d = 3; d >= 0; --d)
        {
            const int coordinate = index % map.extent[d];
            index /= map.extent[d];
            #pragma unroll
            for (int b = 0; b < Count; ++b)
                base[b] += coordinate * map.stride[d][b];
        }
        return out;
    }

    template<typename T, int Count>
    static __device__ __forceinline__ float einsum_product(const EinsumIndex& map, const int (&base)[Count], int i, int j)
    {
        float product = 1.f;
        #pragma unroll
        for (int b = 0; b < Count; ++b)
        {
            const T* data = static_cast<const T*>(map.data[b]);
            product *= (float)data[base[b] + i * map.stride[4][b] + j * map.stride[5][b]];
        }
        return product;
    }

    template<typename T, int Count>
    static __global__ void einsum_short_kernel(EinsumIndex map, T* output)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= map.total)
            return;
        int base[Count];
        const int out = einsum_address(map, index, base);
        float sum = 0.f;
        for (int i = 0; i < map.extent[4]; ++i)
        {
            float row = 0.f;
            for (int j = 0; j < map.extent[5]; ++j)
                row += einsum_product<T>(map, base, i, j);
            sum += row;
        }
        output[out] = sum;
    }

    static __device__ __forceinline__ float einsum_warp_sum(float value)
    {
        #pragma unroll
        for (int delta = 16; delta; delta >>= 1)
            value += __shfl_down_sync(0xffffffffu, value, delta);
        return value;
    }

    template<typename T, int Count>
    static __global__ void einsum_reduce_kernel(EinsumIndex map, T* output)
    {
        __shared__ float partial[8];
        int base[Count];
        const int out = einsum_address(map, blockIdx.x, base);
        const int width = map.extent[5];
        const int terms = map.extent[4] * width;
        float sum = 0.f;
        for (unsigned int k = threadIdx.x; k < terms; k += blockDim.x)
        {
            const int i = width == 1 ? k : k / width;
            sum += einsum_product<T>(map, base, i, k - i * width);
        }
        sum = einsum_warp_sum(sum);
        const int lane = threadIdx.x % 32;
        if (lane == 0)
            partial[threadIdx.x / 32] = sum;
        __syncthreads();
        if (threadIdx.x < 32)
        {
            sum = einsum_warp_sum(lane < blockDim.x / 32 ? partial[lane] : 0.f);
            if (lane == 0)
                output[out] = sum;
        }
    }

    // A short reduction with a common contiguous output axis needs only
    // one row offset per warp, including the padded outer input stride.
    template<typename T>
    static __global__ void einsum_rows_kernel(const T* src, T* dst, int rows, int cols, int terms, int row_step, int step)
    {
        const int x = blockIdx.x * blockDim.x + threadIdx.x;
        const int y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= cols || y >= rows)
            return;
        const T* begin = src + y * row_step + x;
        float sum = 0.f;
        for (int k = 0; k < terms; ++k)
            sum += (float)begin[k * step];
        dst[y * cols + x] = sum;
    }

    template<typename T>
    struct alignas(2 * sizeof(T)) EinsumPair
    {
        T x;
        T y;
    };

    // One CTA reuses both input tiles. For 16-bit storage, even contiguous
    // extents guarantee pair alignment in every row, including batch strides.
    template<typename T, bool Pairs>
    static __global__ void einsum_matrix_kernel(EinsumIndex map, T* output, int a)
    {
        __shared__ float left[16][16];
        __shared__ float right[16][16];
        const int b = 1 - a;
        const int outer = blockIdx.z / map.extent[1];
        const int inner = blockIdx.z % map.extent[1];
        const int x = threadIdx.x * (Pairs ? 2 : 1);
        const int y = threadIdx.y;
        const int row = blockIdx.y * 16 + y;
        const int col = blockIdx.x * 16 + x;
        const int m = map.extent[2], n = map.extent[3], k = map.extent[4];
        const T* lhs = static_cast<const T*>(map.data[a]) + outer * map.stride[0][a] + inner * map.stride[1][a];
        const T* rhs = static_cast<const T*>(map.data[b]) + outer * map.stride[0][b] + inner * map.stride[1][b];
        float first = 0.f, second = 0.f;
        for (int p = 0; p < k; p += 16)
        {
            const unsigned int lpos = (unsigned int)row * map.stride[2][a] + p + x;
            const unsigned int rpos = (unsigned int)(p + y) * map.stride[4][b] + col;
            if (Pairs)
            {
                float l0 = 0.f, l1 = 0.f, r0 = 0.f, r1 = 0.f;
                if (row < m && p + x < k)
                {
                    const EinsumPair<T> v = *reinterpret_cast<const EinsumPair<T>*>(lhs + lpos);
                    l0 = (float)v.x;
                    l1 = (float)v.y;
                }
                if (col < n && p + y < k)
                {
                    const EinsumPair<T> v = *reinterpret_cast<const EinsumPair<T>*>(rhs + rpos);
                    r0 = (float)v.x;
                    r1 = (float)v.y;
                }
                left[y][x] = l0;
                left[y][x + 1] = l1;
                right[y][x] = r0;
                right[y][x + 1] = r1;
            }
            else
            {
                left[y][x] = row < m && p + x < k ? (float)lhs[lpos] : 0.f;
                right[y][x] = col < n && p + y < k ? (float)rhs[rpos] : 0.f;
            }
            __syncthreads();
            #pragma unroll
            for (int t = 0; t < 16; ++t)
            {
                first += left[y][t] * right[t][x];
                if (Pairs)
                    second += left[y][t] * right[t][x + 1];
            }
            __syncthreads();
        }
        if (row < m && col < n)
        {
            const int index = (blockIdx.z * m + row) * n + col;
            const int out = index / map.plane * map.cstep + index % map.plane;
            if (Pairs)
            {
                EinsumPair<T> pair;
                pair.x = first;
                pair.y = second;
                *reinterpret_cast<EinsumPair<T>*>(output + out) = pair;
            }
            else
                output[out] = first;
        }
    }

    template<typename T, int Count>
    static void launch_compact(const EinsumIndex& map, T* output, cudaStream_t stream)
    {
        const int terms = map.extent[4] * map.extent[5];
        if (terms >= 128)
        {
            const int threads_per_block = terms >= 256 ? 256 : 128;
            const int blocks_per_grid = map.total;
            einsum_reduce_kernel<T, Count><<<blocks_per_grid, threads_per_block, 0, stream>>>(map, output);
        }
        else
        {
            const int threads_per_block = 128;
            const int blocks_per_grid = (map.total - 1) / threads_per_block + 1;
            einsum_short_kernel<T, Count><<<blocks_per_grid, threads_per_block, 0, stream>>>(map, output);
        }
    }

    template<typename T>
    static void launch_contraction(const EinsumIndex& map, int count, T* output, cudaStream_t stream)
    {
        if (count == 2 && map.extent[2] >= 16 && map.extent[3] >= 16 && map.extent[4] >= 16 && map.extent[5] == 1
            && map.extent[0] * map.extent[1] <= 65535 && map.extent[2] <= 65535 * 16)
        {
            for (int a = 0; a < 2; ++a)
            {
                const int b = 1 - a;
                if (map.stride[4][a] == 1 && !map.stride[3][a] && map.stride[3][b] == 1 && !map.stride[2][b])
                {
                    const bool pairs = sizeof(T) == 2 && !(map.extent[3] % 2) && !(map.extent[4] % 2);
                    const dim3 threads_per_block(pairs ? 8 : 16, 16);
                    const dim3 blocks_per_grid((map.extent[3] + 15) / 16, (map.extent[2] + 15) / 16,
                                               map.extent[0] * map.extent[1]);
                    if (pairs)
                        einsum_matrix_kernel<T, true><<<blocks_per_grid, threads_per_block, 0, stream>>>(map, output, a);
                    else
                        einsum_matrix_kernel<T, false><<<blocks_per_grid, threads_per_block, 0, stream>>>(map, output, a);
                    return;
                }
            }
        }

        if (count == 1 && map.extent[0] == 1 && map.extent[1] == 1 && map.extent[2] <= 65535 * 4
            && map.extent[3] >= 32 && map.stride[3][0] == 1 && map.extent[4] < 128 && map.extent[5] == 1)
        {
            const dim3 threads_per_block(32, 4);
            const dim3 blocks_per_grid((map.extent[3] - 1) / 32 + 1, (map.extent[2] + 3) / 4);
            einsum_rows_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const T*>(map.data[0]), output, map.extent[2], map.extent[3], map.extent[4],
                map.stride[2][0], map.stride[4][0]);
            return;
        }
        if (count == 1)
            launch_compact<T, 1>(map, output, stream);
        else if (count == 2)
            launch_compact<T, 2>(map, output, stream);
        else if (count == 3)
            launch_compact<T, 3>(map, output, stream);
        else
            launch_compact<T, 4>(map, output, stream);
    }

    static int check_einsum_launch()
    {
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Einsum forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    template<typename T>
    static int launch_einsum(const std::vector<EinsumCudaOperand>& operands, const EinsumCudaShape& shape,
                             CudaMat& output_blob, cudaStream_t stream, CudaAllocator* allocator)
    {
        const int count = (int)operands.size();
        EinsumIndex map = {};
        if (compact_einsum(operands, shape, output_blob, map))
        {
            launch_contraction(map, count, static_cast<T*>(output_blob.gpu_data), stream);
            return check_einsum_launch();
        }

        EinsumOperands batch = {};
        CudaMat descriptors;
        if (count > EinsumOperands::capacity)
        {
            descriptors.create(count, sizeof(EinsumCudaOperand), allocator);
            if (descriptors.empty() || !descriptors.gpu_data)
            {
                NCNN_LOGE("  *  CUDA Einsum forward failed  descriptor allocation failed");
                return -100;
            }
        }
        EinsumCudaOperand* external = static_cast<EinsumCudaOperand*>(descriptors.gpu_data);
        for (int first = 0; first < count;)
        {
            const int n = count - first < EinsumOperands::capacity ? count - first : EinsumOperands::capacity;
            for (int i = 0; i < n; ++i)
                batch.entries[i] = operands[first + i];
            if (external)
            {
                einsum_descriptors_kernel<<<1, 32, 0, stream>>>(batch, external + first, n);
                if (check_einsum_launch() != 0)
                    return -1;
            }
            first += n;
        }

        const int plane = output_blob.w * output_blob.h * output_blob.d;
        const int total = plane * output_blob.c;
        const int threads_per_block = 128;
        const int blocks_per_grid = (total - 1) / threads_per_block + 1;
        einsum_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(shape, batch, external, count,
            static_cast<T*>(output_blob.gpu_data), plane, (int)output_blob.cstep, total);
        return check_einsum_launch();
    }

    int einsum_cuda(const std::vector<EinsumCudaOperand>& operands, const EinsumCudaShape& shape,
                    CudaMat& output_blob, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Einsum forward failed  get_stream returned %d", ret);
            return ret;
        }
        CudaAllocator* allocator = opt.workspace_cudaallocator ? opt.workspace_cudaallocator : cmd.blob_allocator();
        if (output_blob.elemsize == 4u)
            return launch_einsum<float>(operands, shape, output_blob, stream, allocator);
        if (opt.use_bf16_storage)
            return launch_einsum<EinsumBF16>(operands, shape, output_blob, stream, allocator);
        return launch_einsum<__half>(operands, shape, output_blob, stream, allocator);
    }

} // namespace ncnn
#endif // NCNN_CUDA
