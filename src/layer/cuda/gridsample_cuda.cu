// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "gridsample_cuda.h"

#if NCNN_CUDA
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ncnn {

    struct GridSampleBFloat
    {
        unsigned short bits;

        __device__ operator float() const { return __uint_as_float((unsigned int)bits << 16); }
        __device__ void operator=(float value) { bits = (__float_as_uint(value) + 0x8000u) >> 16; }
    };

    struct GridSampleGeometry
    {
        int w, h, d, channels;
        int input_cstep, output_cstep, grid_cstep;
        int spatial, grid_slice, grid_gap;
        int padding_mode;
        bool align_corner, grid_fp32, grid_owned;
    };

    template<typename T>
    struct alignas(2 * sizeof(T)) GridSamplePair
    {
        T x, y;
    };

    template<int Axes, typename G>
    __device__ __forceinline__ float3 read_grid(const G* grid, int i, const GridSampleGeometry& p)
    {
        if (!p.grid_slice)
        {
            return make_float3((float)grid[i], (float)grid[i + p.grid_cstep],
                               Axes == 3 ? (float)grid[i + 2 * p.grid_cstep] : 0.f);
        }

        // The last row of each interleaved slice can be followed by channel padding.
        const int base = i * Axes + (p.grid_gap ? (i / p.grid_slice) * p.grid_gap : 0);
        if constexpr (Axes == 2)
        {
            if (!p.grid_owned)
                return make_float3((float)grid[base], (float)grid[base + 1], 0.f);
            const GridSamplePair<G> xy = *reinterpret_cast<const GridSamplePair<G>*>(grid + base);
            return make_float3((float)xy.x, (float)xy.y, 0.f);
        }
        else
        {
            return make_float3((float)grid[base], (float)grid[base + 1], (float)grid[base + 2]);
        }
    }

    __device__ __forceinline__ float pixel_coord(float normalized, int length, bool align_corner)
    {
        // Keep the CPU rounding before the half-pixel shift, particularly at nearest ties.
        const float u = normalized + 1.f;
        return align_corner ? u * 0.5f * (length - 1) : (__fmul_rn(u, (float)length) - 1.f) * 0.5f;
    }

    __device__ __forceinline__ float padded_coord(float u, int length, const GridSampleGeometry& p)
    {
        if (p.padding_mode == GridSample::Padding_ZEROS)
            return u;
        const float edge = (float)(length - 1);
        if (p.padding_mode == GridSample::Padding_REFLECTION)
        {
            // NCNN reflects once. Only the half-pixel convention clamps afterwards.
            if (p.align_corner)
                return edge - fabsf(fabsf(u) - edge);
            u = length - fabsf(fabsf(u + 0.5f) - length) - 0.5f;
        }
        return fminf(edge, fmaxf(0.f, u));
    }

    template<typename T>
    __device__ __forceinline__ float read_pixel(const T* image, int x, int y, int z, const GridSampleGeometry& p)
    {
        if ((unsigned)x >= (unsigned)p.w || (unsigned)y >= (unsigned)p.h || (unsigned)z >= (unsigned)p.d)
            return 0.f;
        return (float)image[(z * p.h + y) * p.w + x];
    }

    __device__ __forceinline__ float blend(float a, float b, float t)
    {
        return __fadd_rn(a * (1.f - t), b * t);
    }

    template<typename T>
    __device__ __forceinline__ float bilinear(const T* image, int x, int y, int z, float dx, float dy, const GridSampleGeometry& p)
    {
        const float a = read_pixel(image, x, y, z, p);
        const float b = read_pixel(image, x + 1, y, z, p);
        const float c = read_pixel(image, x, y + 1, z, p);
        const float d = read_pixel(image, x + 1, y + 1, z, p);
        return blend(blend(a, b, dx), blend(c, d, dx), dy);
    }

    __device__ __forceinline__ void cubic_axis(float u, int length, const GridSampleGeometry& p, int* taps, float* weights)
    {
        // Cubic sampling pads the integer taps, not the continuous sampling location.
        const float base = floorf(u);
        #pragma unroll
        for (int j = 0; j < 4; j++)
            taps[j] = (int)padded_coord(base + (j - 1), length, p);

        const float t = u - base;
        const float a = 1.f + t;
        const float b = 1.f - t;
        weights[0] = __fsub_rn(-0.75f * a * a * a, -3.75f * a * a) - __fmul_rn(6.f, a) + 3.f;
        weights[1] = __fsub_rn(1.25f * t * t * t, 2.25f * t * t) + 1.f;
        weights[2] = __fsub_rn(1.25f * b * b * b, 2.25f * b * b) + 1.f;
        weights[3] = 1.f - weights[0] - weights[1] - weights[2];
    }

    template<typename T, int Axes, int Mode>
    __global__ void gridsample_kernel(const T* input, const void* grid, T* output, GridSampleGeometry p)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= p.spatial)
            return;

        const float3 uv = (sizeof(T) == 1 || p.grid_fp32) ? read_grid<Axes>((const float*)grid, i, p) : read_grid<Axes>((const T*)grid, i, p);
        const float sx = pixel_coord(uv.x, p.w, p.align_corner);
        const float sy = pixel_coord(uv.y, p.h, p.align_corner);

        if constexpr (Mode == GridSample::Interpolation_BICUBIC)
        {
            int x[4], y[4];
            float wx[4], wy[4];
            cubic_axis(sx, p.w, p, x, wx);
            cubic_axis(sy, p.h, p, y, wy);
            for (unsigned q = blockIdx.y; q < p.channels; q += gridDim.y)
            {
                const T* image = input + q * p.input_cstep;
                float v = 0.f;
                #pragma unroll
                for (int r = 0; r < 4; r++)
                {
                    float row = 0.f;
                    #pragma unroll
                    for (int j = 0; j < 4; j++)
                        row = __fadd_rn(row, read_pixel(image, x[j], y[r], 0, p) * wx[j]);
                    v = __fadd_rn(v, row * wy[r]);
                }
                output[q * p.output_cstep + i] = v;
            }
        }
        else
        {
            const float ux = padded_coord(sx, p.w, p);
            const float uy = padded_coord(sy, p.h, p);
            const float uz = Axes == 3 ? padded_coord(pixel_coord(uv.z, p.d, p.align_corner), p.d, p) : 0.f;
            constexpr float shift = Mode == GridSample::Interpolation_NEAREST ? 0.5f : 0.f;
            const int x = __float2int_rd(ux + shift);
            const int y = __float2int_rd(uy + shift);
            const int z = __float2int_rd(uz + shift);
            for (unsigned q = blockIdx.y; q < p.channels; q += gridDim.y)
            {
                const T* image = input + q * p.input_cstep;
                if constexpr (Mode == GridSample::Interpolation_NEAREST)
                {
                    T value{};
                    if ((unsigned)x < (unsigned)p.w && (unsigned)y < (unsigned)p.h && (unsigned)z < (unsigned)p.d)
                        value = image[(z * p.h + y) * p.w + x];
                    output[q * p.output_cstep + i] = value;
                }
                else
                {
                    float v = bilinear(image, x, y, z, ux - x, uy - y, p);
                    if constexpr (Axes == 3)
                    {
                        const float back = bilinear(image, x, y, z + 1, ux - x, uy - y, p);
                        v = blend(v, back, uz - z);
                    }
                    output[q * p.output_cstep + i] = v;
                }
            }
        }
    }

    template<typename T>
    static void launch_gridsample(const CudaMat& input_blob, const CudaMat& grid, CudaMat& output_blob, int sample_type, const GridSampleGeometry& p, cudaStream_t stream)
    {
        const T* input = static_cast<const T*>(input_blob.gpu_data);
        T* output = static_cast<T*>(output_blob.gpu_data);
        const dim3 threads_per_block(128);
        const dim3 blocks_per_grid((p.spatial + threads_per_block.x - 1) / threads_per_block.x, p.channels < 65535 ? p.channels : 65535);
        if (sample_type == GridSample::Interpolation_NEAREST)
        {
            if (input_blob.dims == 3)
                gridsample_kernel<T, 2, GridSample::Interpolation_NEAREST><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, grid.gpu_data, output, p);
            else
                gridsample_kernel<T, 3, GridSample::Interpolation_NEAREST><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, grid.gpu_data, output, p);
        }
        else if constexpr (sizeof(T) != 1)
        {
            if (sample_type == GridSample::Interpolation_BICUBIC)
                gridsample_kernel<T, 2, GridSample::Interpolation_BICUBIC><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, grid.gpu_data, output, p);
            else if (input_blob.dims == 3)
                gridsample_kernel<T, 2, GridSample::Interpolation_BILINEAR><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, grid.gpu_data, output, p);
            else
                gridsample_kernel<T, 3, GridSample::Interpolation_BILINEAR><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, grid.gpu_data, output, p);
        }
    }

    int gridsample_cuda(const CudaMat& input_blob, const CudaMat& grid, CudaMat& output_blob,
                        int sample_type, int padding_mode, bool align_corner, bool permute_fusion, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA GridSample forward failed  get_stream returned %d", ret);
            return ret;
        }

        const int slice = permute_fusion ? 0 : grid.h * grid.d;
        const GridSampleGeometry p = {
            input_blob.w, input_blob.h, input_blob.d, input_blob.c,
            (int)input_blob.cstep, (int)output_blob.cstep, (int)grid.cstep,
            output_blob.w * output_blob.h * output_blob.d, slice, (int)grid.cstep - slice * grid.w,
            padding_mode, align_corner, grid.elemsize == 4u, grid.refcount != 0
        };

        if (input_blob.elemsize == 1u)
        {
            if (!opt.use_int8_storage || sample_type != GridSample::Interpolation_NEAREST || !p.grid_fp32)
            {
                NCNN_LOGE("  *  CUDA GridSample forward failed  INT8 requires nearest sampling and an FP32 grid");
                return -1;
            }
            launch_gridsample<signed char>(input_blob, grid, output_blob, sample_type, p, stream);
        }
        else if (input_blob.elemsize == 4u)
            launch_gridsample<float>(input_blob, grid, output_blob, sample_type, p, stream);
        else if (opt.use_bf16_storage)
            launch_gridsample<GridSampleBFloat>(input_blob, grid, output_blob, sample_type, p, stream);
        else
            launch_gridsample<__half>(input_blob, grid, output_blob, sample_type, p, stream);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA GridSample forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn
#endif // NCNN_CUDA
