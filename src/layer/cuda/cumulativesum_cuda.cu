// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "cumulativesum_cuda.h"

#if NCNN_CUDA

#include <cub/cub.cuh>
#include <limits.h>

namespace ncnn {

    // Consecutive lanes scan consecutive columns. The carry belongs to one
    // row only, so neither the tail nor channel padding enters the next row.
    static __global__ void cumulativesum_rows_kernel(float* data, int width, int rows, int rows_per_channel, size_t cstep)
    {
        const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
        if (row >= rows)
            return;

        const int lane = threadIdx.x & 31;
        const int channel = row / rows_per_channel;
        float* ptr = data + channel * cstep + (size_t)(row - channel * rows_per_channel) * width;
        float carry = 0.f;
        for (unsigned int base = 0; base < width; base += 32)
        {
            const unsigned int x = base + lane;
            float value = x < width ? ptr[x] : 0.f;
            #pragma unroll
            for (int delta = 1; delta < 32; delta *= 2)
            {
                const float left = __shfl_up_sync(0xffffffffu, value, delta);
                if (lane >= delta)
                    value += left;
            }
            value += carry;
            if (x < width)
                ptr[x] = value;
            carry = __shfl_sync(0xffffffffu, value, 31);
        }
    }

    /**
     * @brief Generic cumulative sum kernel for all dim/axis combinations.
     *
     * For a tensor with axis = k:
     *   - outer_size = product of dimensions before axis k
     *   - ax_size    = dim[axis] (number of elements to cumulatively sum)
     *   - inner_size = product of dimensions after axis k (= stride between consecutive axis elements)
     *
     * Each thread handles one independent cumulative sum segment (sequential scan).
     *
     * @param data        Pointer to GPU data array
     * @param outer_size  Product of dimensions before the target axis
     * @param ax_size     Size of the target axis (segment length)
     * @param inner_size  Product of dimensions after the target axis (segment stride)
     * @param outer_groups_per_channel  Product of dimensions before the target axis within one channel
     * @param channel_stride  Element stride between channel blocks
     * @param axis_stride Element stride between values on the cumulative axis
     */
    __global__ void cumulativesum_kernel(float* data, int outer_size, int ax_size, int inner_size, int outer_groups_per_channel, size_t channel_stride, size_t axis_stride)
    {
        int num_segments = outer_size * inner_size;
        int seg_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (seg_idx >= num_segments) return;

        // Decompose segment index into outer/inner parts
        int outer_idx = seg_idx / inner_size;
        int inner_idx = seg_idx % inner_size;

        // Base pointer for this segment, honoring padded channel storage
        const int outer_block_size = ax_size * inner_size;
        const int channel_idx = outer_idx / outer_groups_per_channel;
        const int outer_idx_in_channel = outer_idx - channel_idx * outer_groups_per_channel;
        float* base = data + (size_t)channel_idx * channel_stride + (size_t)outer_idx_in_channel * outer_block_size + inner_idx;

        // Sequential inclusive cumulative sum along the axis
        float accum = 0.0f;
        for (int i = 0; i < ax_size; i++)
        {
            accum += base[i * axis_stride];
            base[i * axis_stride] = accum;
        }
    }

    int cumulativesum_cuda_inplace(CudaMat& input_blob, int axis, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CumulativeSum inplace failed  get_stream returned %d", ret);
            return ret;
        }

        int dims = input_blob.dims;
        int positive_axis = axis < 0 ? dims + axis : axis;

        float* data = static_cast<float*>(input_blob.gpu_data);
        int threads_per_block = 256;

        // ---- dims == 1: single 1D array, use efficient CUB scan ----
        if (dims == 1)
        {
            size_t temp_storage_bytes = 0;

            cudaError_t err = cub::DeviceScan::InclusiveSum(nullptr, temp_storage_bytes, data, data, input_blob.w, stream);
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA CumulativeSum inplace failed  scan workspace query failed  %s", cudaGetErrorString(err));
                return -1;
            }

            CudaAllocator* allocator = opt.workspace_cudaallocator ? opt.workspace_cudaallocator : cmd.blob_allocator();
            // The graph allocator gives CUB a stable, aligned slice during capture.
            CudaMat workspace;
            if (allocator && temp_storage_bytes <= INT_MAX - 255u)
                workspace.create((int)temp_storage_bytes, (size_t)1u, allocator);
            if (workspace.empty())
            {
                NCNN_LOGE("  *  CUDA CumulativeSum inplace failed  scan workspace allocation failed");
                return -100;
            }

            err = cub::DeviceScan::InclusiveSum(workspace.gpu_data, temp_storage_bytes, data, data, input_blob.w, stream);
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA CumulativeSum inplace failed  inclusive scan failed  %s", cudaGetErrorString(err));
                return -1;
            }
            return 0;
        }

        // ---- Compute segment parameters from dims and axis ----
        int outer_size = 1;
        int ax_size = 1;
        int inner_size = 1; // stride between consecutive axis elements

        if (dims == 2)
        {
            int w = input_blob.w;
            int h = input_blob.h;

            if (positive_axis == 0)
            {
                // sum over rows: per-column prefix sum (h elements, stride = w)
                outer_size = 1;
                ax_size = h;
                inner_size = w;
            }
            else // positive_axis == 1
            {
                // sum over columns: per-row prefix sum (w elements, contiguous stride = 1)
                outer_size = h;
                ax_size = w;
                inner_size = 1;
            }
        }
        else if (dims == 3)
        {
            int w = input_blob.w;
            int h = input_blob.h;
            int c = input_blob.c;

            if (positive_axis == 0)
            {
                // sum over channels: per-position prefix sum (c elements, stride = cstep)
                outer_size = 1;
                ax_size = c;
                inner_size = h * w;
            }
            else if (positive_axis == 1)
            {
                // sum over rows within each channel (h elements, stride = w)
                outer_size = c;
                ax_size = h;
                inner_size = w;
            }
            else // positive_axis == 2
            {
                // sum over columns within each channel (w elements, contiguous stride = 1)
                outer_size = c * h;
                ax_size = w;
                inner_size = 1;
            }
        }
        else if (dims == 4)
        {
            int w = input_blob.w;
            int h = input_blob.h;
            int d = input_blob.d;
            int c = input_blob.c;

            if (positive_axis == 0)
            {
                // sum over channels: per-position prefix sum (c elements, stride = cstep)
                outer_size = 1;
                ax_size = c;
                inner_size = d * h * w;
            }
            else if (positive_axis == 1)
            {
                // sum over depth within each channel (d elements, stride = cstep)
                outer_size = c;
                ax_size = d;
                inner_size = h * w;
            }
            else if (positive_axis == 2)
            {
                // sum over rows within each depth slice (h elements, stride = w)
                outer_size = c * d;
                ax_size = h;
                inner_size = w;
            }
            else // positive_axis == 3
            {
                // sum over columns within each depth slice (w elements, contiguous stride = 1)
                outer_size = c * d * h;
                ax_size = w;
                inner_size = 1;
            }
        }

        int num_segments = outer_size * inner_size;
        int blocks_per_grid = (num_segments + threads_per_block - 1) / threads_per_block;
        const int channel_size = input_blob.w * input_blob.h * input_blob.d;
        const int outer_groups_per_channel = positive_axis == 0 ? 1 : channel_size / (ax_size * inner_size);
        const size_t axis_stride = dims >= 3 && positive_axis == 0 ? input_blob.cstep : (size_t)inner_size;

        if (positive_axis == dims - 1 && ax_size >= 16)
        {
            threads_per_block = 128;
            blocks_per_grid = (num_segments - 1) / (threads_per_block / 32) + 1;
            cumulativesum_rows_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                data, ax_size, num_segments, outer_groups_per_channel, input_blob.cstep);
        }
        else
        {
            cumulativesum_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                data, outer_size, ax_size, inner_size, outer_groups_per_channel, input_blob.cstep, axis_stride);
        }
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CumulativeSum inplace failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
