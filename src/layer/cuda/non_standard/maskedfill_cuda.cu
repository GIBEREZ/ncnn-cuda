// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "maskedfill_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>

namespace ncnn {

    struct MaskedFillAxis
    {
        unsigned int extent;
        unsigned int data_step;
        unsigned int mask_step;
        unsigned int output_step;
    };

    struct MaskedFillLayout
    {
        MaskedFillAxis axis[4];
        int dims;
    };

    // CudaMat stores rank 3 as [c,h,w] and rank 4 as [c,d,h,w].
    // A zero stride repeats a singleton or missing axis without materializing it.
    static unsigned int maskedfill_stride(const CudaMat& m, int axis)
    {
        if (axis == 0)
            return m.w == 1 ? 0 : 1;
        if (axis == 1)
            return m.h == 1 ? 0 : m.w;
        if (axis == 2 && m.dims == 4)
            return m.d == 1 ? 0 : m.w * m.h;
        return axis == m.dims - 1 && m.c > 1 ? (unsigned int)m.cstep : 0;
    }

    static MaskedFillLayout maskedfill_layout(const CudaMat& data, const CudaMat& mask, const CudaMat& output_blob)
    {
        const int extent[] = {output_blob.w, output_blob.h, output_blob.dims == 3 ? output_blob.c : output_blob.d, output_blob.c};
        MaskedFillLayout layout = {};
        for (int i = 0; i < output_blob.dims; i++)
        {
            if (extent[i] == 1)
                continue;

            const MaskedFillAxis axis = {(unsigned int)extent[i], maskedfill_stride(data, i),
                                         maskedfill_stride(mask, i), maskedfill_stride(output_blob, i)};
            // Merge contiguous axes only if no tensor has a broadcast or padding boundary.
            if (layout.dims > 0)
            {
                MaskedFillAxis& prev = layout.axis[layout.dims - 1];
                if (prev.extent * prev.data_step == axis.data_step
                    && prev.extent * prev.mask_step == axis.mask_step
                    && prev.extent * prev.output_step == axis.output_step)
                {
                    prev.extent *= axis.extent;
                    continue;
                }
            }
            layout.axis[layout.dims++] = axis;
        }
        return layout;
    }

    template<typename T, typename M>
    static __global__ void maskedfill_kernel(const T* data, const M* mask, T* output, T fill,
                                             MaskedFillLayout layout, unsigned int count)
    {
        unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= count)
            return;

        unsigned int di = 0;
        unsigned int mi = 0;
        unsigned int oi = 0;
#pragma unroll
        for (int i = 0; i < 4; i++)
        {
            if (i >= layout.dims)
                break;
            const MaskedFillAxis& axis = layout.axis[i];
            const unsigned int next = i + 1 == layout.dims ? 0 : index / axis.extent;
            const unsigned int pos = index - next * axis.extent;
            di += pos * axis.data_step;
            mi += pos * axis.mask_step;
            oi += pos * axis.output_step;
            index = next;
        }

        // Ignore only the sign bit of floating masks. Both signed zeros are
        // false, while subnormals and NaNs are true even with fast math.
        const unsigned int bits = sizeof(M) == 1 ? 0xffu : sizeof(M) == 2 ? 0x7fffu : 0x7fffffffu;
        output[oi] = (mask[mi] & bits) ? fill : data[di];
    }

    template<typename T>
    static int launch_maskedfill(const CudaMat& data, const CudaMat& mask, CudaMat& output_blob, T fill, cudaStream_t stream)
    {
        const MaskedFillLayout layout = maskedfill_layout(data, mask, output_blob);
        const unsigned int count = output_blob.w * output_blob.h * output_blob.d * output_blob.c;
        const unsigned int threads_per_block = 256;
        const unsigned int blocks_per_grid = (count + threads_per_block - 1) / threads_per_block;
        const T* input = static_cast<const T*>(data.gpu_data);
        T* output = static_cast<T*>(output_blob.gpu_data);
        if (mask.elemsize == 1u)
            maskedfill_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(input, static_cast<const unsigned char*>(mask.gpu_data), output, fill, layout, count);
        else if (mask.elemsize == 2u)
            maskedfill_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(input, static_cast<const unsigned short*>(mask.gpu_data), output, fill, layout, count);
        else
            maskedfill_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(input, static_cast<const unsigned int*>(mask.gpu_data), output, fill, layout, count);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA MaskedFill forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    int maskedfill_cuda(const CudaMat& data, const CudaMat& mask, CudaMat& output_blob, unsigned int fill_bits, CudaCompute& cmd, const Option& opt)
    {
        (void)opt;
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA MaskedFill forward failed  get_stream returned %d", ret);
            return ret;
        }

        if (data.elemsize == 1u)
            return launch_maskedfill(data, mask, output_blob, (unsigned char)fill_bits, stream);
        if (data.elemsize == 2u)
            return launch_maskedfill(data, mask, output_blob, (unsigned short)fill_bits, stream);
        return launch_maskedfill(data, mask, output_blob, fill_bits, stream);
    }

} // namespace ncnn

#endif // NCNN_CUDA
