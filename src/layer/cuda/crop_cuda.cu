// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "crop_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>
#include <stdint.h>

namespace ncnn {

    namespace {

        int check_crop_launch()
        {
            const cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA Crop forward failed  kernel launch failed  %s", cudaGetErrorString(err));
                return -1;
            }
            return 0;
        }

        // A full-width crop is contiguous per channel unless rows are omitted
        // between depth planes. Map the two possible gaps to separate grid axes.
        template<typename T, typename V>
        __global__ void crop_runs_kernel(const T* __restrict__ src, T* __restrict__ dst,
                                         size_t in_cstep, size_t out_cstep, unsigned in_plane, unsigned count)
        {
            const unsigned lanes = sizeof(V) / sizeof(T);
            const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
            src += blockIdx.z * in_cstep + blockIdx.y * in_plane;
            dst += blockIdx.z * out_cstep + blockIdx.y * count;

            if (i < count / lanes)
            {
                reinterpret_cast<V*>(dst)[i] = reinterpret_cast<const V*>(src)[i];
            }
            else if (lanes > 1 && i == count / lanes)
            {
                // Never round up a partial vector into another row or past the allocation.
                for (unsigned j = i * lanes; j < count; ++j)
                    dst[j] = src[j];
            }
        }

        template<typename T, typename V>
        int copy_runs(const T* src, T* dst, size_t in_cstep, size_t out_cstep,
                      unsigned in_plane, unsigned count, unsigned planes, unsigned channels, cudaStream_t stream)
        {
            const unsigned threads_per_block = 128;
            const unsigned lanes = sizeof(V) / sizeof(T);
            const dim3 blocks_per_grid((count - 1) / (threads_per_block * lanes) + 1, planes, channels);
            crop_runs_kernel<T, V><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                src, dst, in_cstep, out_cstep, in_plane, count);
            return check_crop_launch();
        }

        // Widths and strides are in units of Word. Narrow rows share a warp.
        template<typename Word, bool volume>
        __global__ void crop_rows_kernel(const Word* __restrict__ src, Word* __restrict__ dst,
                                         unsigned in_w, unsigned in_h, size_t in_cstep,
                                         unsigned out_w, unsigned out_h, unsigned out_d, size_t out_cstep)
        {
            const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
            const unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
            if (x >= out_w || y >= out_h)
                return;

            const unsigned q = volume ? blockIdx.z / out_d : blockIdx.z;
            const unsigned z = volume ? blockIdx.z - q * out_d : 0;
            const size_t src_index = q * in_cstep + (z * in_h + y) * in_w + x;
            const size_t dst_index = q * out_cstep + (z * out_h + y) * out_w + x;
            dst[dst_index] = src[src_index];
        }

        template<typename Word, typename T>
        int copy_rows(const T* src, T* dst, const CudaMat& input_blob, const CudaMat& output_blob, cudaStream_t stream)
        {
            const unsigned lanes = sizeof(Word) / sizeof(T);
            const unsigned in_w = input_blob.w / lanes;
            const unsigned out_w = output_blob.w / lanes;
            const unsigned out_h = output_blob.h;
            const unsigned out_d = output_blob.d;
            const size_t in_cstep = input_blob.cstep / lanes;
            const size_t out_cstep = output_blob.cstep / lanes;
            unsigned columns = 32;
            while (columns > 1 && out_w <= columns / 2)
                columns /= 2;
            const dim3 threads_per_block(columns, columns >= 8 ? 256 / columns : 32);
            const dim3 blocks_per_grid((out_w - 1) / columns + 1, (out_h - 1) / threads_per_block.y + 1, output_blob.c * out_d);

            if (out_d == 1)
                crop_rows_kernel<Word, false><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    (const Word*)src, (Word*)dst, in_w, input_blob.h, in_cstep, out_w, out_h, out_d, out_cstep);
            else
                crop_rows_kernel<Word, true><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    (const Word*)src, (Word*)dst, in_w, input_blob.h, in_cstep, out_w, out_h, out_d, out_cstep);
            return check_crop_launch();
        }

        // Flatten the launch when the number of planes or row tiles exceeds
        // a CUDA grid axis. CudaMat bounds the element count by INT_MAX.
        template<typename T>
        __global__ void crop_flat_kernel(const T* __restrict__ src, T* __restrict__ dst,
                                         unsigned in_w, unsigned in_h, size_t in_cstep,
                                         unsigned out_w, unsigned out_h, unsigned out_d, size_t out_cstep,
                                         unsigned channel_size, unsigned total)
        {
            const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= total)
                return;

            const unsigned q = i / channel_size;
            const unsigned index = i - q * channel_size;
            const unsigned row = index / out_w;
            const unsigned z = out_d > 1 ? row / out_h : 0;
            const unsigned src_row = row + z * (in_h - out_h);
            dst[q * out_cstep + index] = src[q * in_cstep + src_row * in_w + (index - row * out_w)];
        }

        template<typename T>
        int copy_crop(const CudaMat& input_blob, CudaMat& output_blob, int woffset, int hoffset, int doffset, int coffset, cudaStream_t stream)
        {
            const int dims = input_blob.dims;
            const unsigned in_w = input_blob.w;
            const unsigned in_h = input_blob.h;
            const unsigned out_w = output_blob.w;
            const unsigned out_h = output_blob.h;
            const unsigned out_d = output_blob.d;
            const unsigned out_c = output_blob.c;
            const size_t in_cstep = input_blob.cstep;
            const size_t out_cstep = output_blob.cstep;
            const T* src = static_cast<const T*>(input_blob.gpu_data);
            T* dst = static_cast<T*>(output_blob.gpu_data);
            if (!src || !dst)
            {
                NCNN_LOGE("  *  CUDA Crop forward failed  missing device data");
                return -1;
            }

            src += (size_t)coffset * in_cstep + ((size_t)doffset * in_h + hoffset) * in_w + woffset;
            const unsigned channel_size = out_w * out_h * out_d;
            if (dims == 1 || (dims == 2 && (out_w == in_w || out_h == 1)))
            {
                const cudaError_t err = cudaMemcpyAsync(dst, src, channel_size * sizeof(T), cudaMemcpyDeviceToDevice, stream);
                if (err != cudaSuccess)
                {
                    NCNN_LOGE("  *  CUDA Crop forward failed  cudaMemcpyAsync failed  %s", cudaGetErrorString(err));
                    return -1;
                }
                return 0;
            }

            // Reserve the pitched copy for wide rows. A warp can copy several narrow rows.
            if (dims == 2 && out_w > 128)
            {
                const size_t pitch = out_w * sizeof(T);
                const cudaError_t err = cudaMemcpy2DAsync(dst, pitch, src, in_w * sizeof(T), pitch, out_h,
                                                          cudaMemcpyDeviceToDevice, stream);
                if (err != cudaSuccess)
                {
                    NCNN_LOGE("  *  CUDA Crop forward failed  cudaMemcpy2DAsync failed  %s", cudaGetErrorString(err));
                    return -1;
                }
                return 0;
            }

            // Include the effective source offset and both channel strides for views.
            uintptr_t alignment = (uintptr_t)src | (uintptr_t)dst | ((in_cstep | out_cstep) * sizeof(T));
            if (out_w == in_w)
            {
                const bool skip_rows = out_h != in_h && out_d > 1;
                const unsigned planes = skip_rows ? out_d : 1;
                const unsigned in_plane = skip_rows ? in_w * in_h : 0;
                unsigned count = skip_rows ? out_w * out_h : channel_size;
                unsigned channels = out_c;

                // Merge adjacent runs without copying gaps from a parent view.
                if (!skip_rows && in_cstep == channel_size && out_cstep == channel_size)
                {
                    count = out_c * channel_size;
                    channels = 1;
                }
                if (skip_rows)
                    alignment |= (in_plane | count) * sizeof(T);

                if (planes <= 65535 && channels <= 65535)
                {
                    if ((alignment & 15) == 0)
                        return copy_runs<T, uint4>(src, dst, in_cstep, out_cstep, in_plane, count, planes, channels, stream);
                    if ((alignment & 7) == 0)
                        return copy_runs<T, uint2>(src, dst, in_cstep, out_cstep, in_plane, count, planes, channels, stream);
                    return copy_runs<T, T>(src, dst, in_cstep, out_cstep, in_plane, count, planes, channels, stream);
                }
            }

            if ((size_t)out_c * out_d <= 65535 && out_h <= 65535 * 8)
            {
                alignment |= (in_w | out_w) * sizeof(T);
                if ((alignment & 15) == 0)
                    return copy_rows<uint4>(src, dst, input_blob, output_blob, stream);
                if ((alignment & 7) == 0)
                    return copy_rows<uint2>(src, dst, input_blob, output_blob, stream);
                if (sizeof(T) < 4 && (alignment & 3) == 0)
                    return copy_rows<unsigned>(src, dst, input_blob, output_blob, stream);
                return copy_rows<T>(src, dst, input_blob, output_blob, stream);
            }

            const unsigned total = channel_size * out_c;
            const unsigned threads_per_block = 256;
            const unsigned blocks_per_grid = (total - 1) / threads_per_block + 1;
            crop_flat_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                src, dst, in_w, in_h, in_cstep, out_w, out_h, out_d, out_cstep, channel_size, total);
            return check_crop_launch();
        }

    } // namespace

    int crop_cuda_read_params(const CudaMat& reference_blob, int required, int* param_data, CudaCompute& cmd, const Option& opt)
    {
        if (!reference_blob.gpu_data || reference_blob.elemsize != sizeof(int) || (size_t)reference_blob.w * reference_blob.h * reference_blob.d < (size_t)required)
        {
            NCNN_LOGE("  *  CUDA Crop forward failed  expected %d contiguous int32 crop parameters", required);
            return -1;
        }

        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Crop forward failed  get_stream returned %d", ret);
            return ret;
        }

        cudaError_t err = cudaMemcpyAsync(param_data, reference_blob.gpu_data, (size_t)required * sizeof(int), cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Crop forward failed  parameter download failed  %s", cudaGetErrorString(err));
            return -1;
        }

        // The host needs these offsets and sizes before allocating the output.
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Crop forward failed  waiting for crop parameters failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    int crop_cuda(const CudaMat& input_blob, CudaMat& output_blob, int woffset, int hoffset, int doffset, int coffset, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Crop forward failed  get_stream returned %d", ret);
            return ret;
        }

        if (input_blob.elemsize == 2u)
            return copy_crop<unsigned short>(input_blob, output_blob, woffset, hoffset, doffset, coffset, stream);
        if (input_blob.elemsize == 1u)
            return copy_crop<unsigned char>(input_blob, output_blob, woffset, hoffset, doffset, coffset, stream);
        return copy_crop<unsigned>(input_blob, output_blob, woffset, hoffset, doffset, coffset, stream);
    }

} // namespace ncnn

#endif // NCNN_CUDA
