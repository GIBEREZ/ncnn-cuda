// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "fold_cuda.h"

#if NCNN_CUDA
#include <cuda_fp16.h>

namespace ncnn {

    struct FoldBF16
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

    struct FoldGeometry
    {
        int w, h, c, cstep;
        int columns_w, columns_h;
        int kw, kh, dx, dy, sx, sy, left, top;
    };

    // One writer per valid output pixel. Accumulate in the CPU tap order
    // while cropping implicit padding, including holes left by the stride.
    template<typename T>
    static __global__ void fold_kernel(const T* __restrict__ input, T* __restrict__ output, FoldGeometry g)
    {
        const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
        const int plane = g.w * g.h;
        if (index >= (unsigned int)(plane * g.c))
            return;

        const int q = index / plane;
        const int pixel = index - q * plane;
        const int x = pixel % g.w + g.left;
        const int y = pixel / g.w + g.top;
        const int columns = g.columns_w * g.columns_h;
        const T* src = input + q * g.kw * g.kh * columns;
        float sum = 0.f;
        for (int u = 0; u < g.kh; ++u)
        {
            const int i = y - u * g.dy;
            if (i < 0 || i % g.sy || i / g.sy >= g.columns_h)
                continue;
            for (int v = 0; v < g.kw; ++v)
            {
                const int j = x - v * g.dx;
                if (j >= 0 && j % g.sx == 0 && j / g.sx < g.columns_w)
                    sum += (float)src[(u * g.kw + v) * columns + i / g.sy * g.columns_w + j / g.sx];
            }
        }
        output[q * g.cstep + pixel] = sum;
    }

    // A fixed stencil lets every warp read adjacent columns or, at stride
    // two, the same tap in alternating lanes. Avoid divisions in the tap loop.
    template<typename T, int Kernel, int Stride>
    static __global__ void fold_stencil_kernel(const T* __restrict__ input, T* __restrict__ output, FoldGeometry g)
    {
        const int ox = blockIdx.x * blockDim.x + threadIdx.x;
        const int oy = blockIdx.y * blockDim.y + threadIdx.y;
        if (ox >= g.w || oy >= g.h)
            return;

        const int x = ox + g.left;
        const int y = oy + g.top;
        const int columns = g.columns_w * g.columns_h;
        const T* src = input + blockIdx.z * (Kernel * Kernel * columns);
        float sum = 0.f;
        if (Stride == 1 && x >= (Kernel - 1) * g.dx && y >= (Kernel - 1) * g.dy
            && x < g.columns_w && y < g.columns_h)
        {
            const int start = y * g.columns_w + x;
            const int row_step = Kernel * columns - g.dy * g.columns_w;
            const int col_step = columns - g.dx;
            #pragma unroll
            for (int u = 0; u < Kernel; ++u)
            {
                #pragma unroll
                for (int v = 0; v < Kernel; ++v)
                    sum += (float)src[start + u * row_step + v * col_step];
            }
            output[blockIdx.z * g.cstep + oy * g.w + ox] = sum;
            return;
        }

        #pragma unroll
        for (int u = 0; u < Kernel; ++u)
        {
            const int i = y - u * g.dy;
            if (i < 0 || i % Stride || i / Stride >= g.columns_h)
                continue;
            #pragma unroll
            for (int v = 0; v < Kernel; ++v)
            {
                const int j = x - v * g.dx;
                if (j >= 0 && j % Stride == 0 && j / Stride < g.columns_w)
                    sum += (float)src[(u * Kernel + v) * columns + i / Stride * g.columns_w + j / Stride];
            }
        }
        output[blockIdx.z * g.cstep + oy * g.w + ox] = sum;
    }

    // For unit dilation, step through only the contributing columns.
    // Walking backwards preserves increasing tap order and also supports
    // non-overlapping patches and gaps when the stride exceeds the kernel.
    template<typename T>
    static __global__ void fold_columns_kernel(const T* __restrict__ input, T* __restrict__ output, FoldGeometry g)
    {
        const int ox = blockIdx.x * blockDim.x + threadIdx.x;
        const int oy = blockIdx.y * blockDim.y + threadIdx.y;
        if (ox >= g.w || oy >= g.h)
            return;
        const int x = ox + g.left;
        const int y = oy + g.top;
        const int ix = min(x / g.sx, g.columns_w - 1);
        const int iy = min(y / g.sy, g.columns_h - 1);
        const int columns = g.columns_w * g.columns_h;
        const T* src = input + blockIdx.z * (g.kw * g.kh * columns);
        float sum = 0.f;
        for (int i = iy; i >= 0 && y - i * g.sy < g.kh; --i)
        {
            const int row = (y - i * g.sy) * g.kw;
            for (int j = ix; j >= 0 && x - j * g.sx < g.kw; --j)
            {
                const int tap = row + (x - j * g.sx);
                sum += (float)src[tap * columns + i * g.columns_w + j];
            }
        }
        output[blockIdx.z * g.cstep + oy * g.w + ox] = sum;
    }

    template<typename T>
    static void launch_fold(const CudaMat& input_blob, CudaMat& output_blob, FoldGeometry g, cudaStream_t stream)
    {
        const T* input = static_cast<const T*>(input_blob.gpu_data);
        T* output = static_cast<T*>(output_blob.gpu_data);
        const bool stencil = g.kw == g.kh && g.sx == g.sy
                             && ((g.kw == 3 && g.sx <= 2) || (g.kw == 5 && g.sx == 1));
        if (g.c <= 65535 && g.h <= 65535 * 4 && (stencil || (g.dx == 1 && g.dy == 1)))
        {
            const dim3 threads_per_block(32, 4);
            const dim3 blocks_per_grid((g.w - 1) / 32 + 1, (g.h - 1) / 4 + 1, g.c);
            if (!stencil)
                fold_columns_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, g);
            else if (g.kw == 5)
                fold_stencil_kernel<T, 5, 1><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, g);
            else if (g.sx == 2)
                fold_stencil_kernel<T, 3, 2><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, g);
            else
                fold_stencil_kernel<T, 3, 1><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, g);
            return;
        }

        const int threads_per_block = 256;
        const int blocks_per_grid = (g.w * g.h * g.c - 1) / threads_per_block + 1;
        fold_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, g);
    }

    int fold_cuda(const CudaMat& input_blob, CudaMat& output_blob, const Fold& params,
                  int columns_w, int columns_h, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Fold forward failed  get_stream returned %d", ret);
            return ret;
        }

        const FoldGeometry g = {output_blob.w, output_blob.h, output_blob.c, (int)output_blob.cstep, columns_w, columns_h,
                                params.kernel_w, params.kernel_h, params.dilation_w, params.dilation_h,
                                params.stride_w, params.stride_h, params.pad_left, params.pad_top};
        // A unit kernel without padding or subsampling is a plain copy.
        // The column matrix has no channel padding, so copy logical rows.
        if (g.kw == 1 && g.kh == 1 && g.sx == 1 && g.sy == 1 && !g.left && !g.top
            && g.columns_w == g.w && g.columns_h == g.h)
        {
            const size_t row = input_blob.w * input_blob.elemsize;
            const size_t pitch = output_blob.cstep * output_blob.elemsize;
            const cudaError_t err = pitch == row
                ? cudaMemcpyAsync(output_blob.gpu_data, input_blob.gpu_data, row * g.c, cudaMemcpyDeviceToDevice, stream)
                : cudaMemcpy2DAsync(output_blob.gpu_data, pitch, input_blob.gpu_data, row, row, g.c, cudaMemcpyDeviceToDevice, stream);
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA Fold forward failed  column copy failed  %s", cudaGetErrorString(err));
                return -1;
            }
            return 0;
        }
        if (input_blob.elemsize == 4u)
            launch_fold<float>(input_blob, output_blob, g, stream);
        else if (opt.use_bf16_storage)
            launch_fold<FoldBF16>(input_blob, output_blob, g, stream);
        else
            launch_fold<__half>(input_blob, output_blob, g, stream);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Fold forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn
#endif // NCNN_CUDA
