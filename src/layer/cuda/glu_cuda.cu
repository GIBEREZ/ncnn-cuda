// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "glu_cuda.h"

#if NCNN_CUDA
#include <cuda_fp16.h>
#include <stdint.h>

namespace ncnn {

    struct GluLayout
    {
        unsigned count;
        unsigned run;
        unsigned skip;
        unsigned gate;
        unsigned plane;
        unsigned input_padding;
        unsigned output_padding;
    };

    template<typename T, int lanes>
    struct alignas(sizeof(T) * lanes) GluVector
    {
        T values[lanes];
    };

    template<bool bf16>
    static __device__ float glu_value(float x, float gate)
    {
        return x * __frcp_rn(1.f + __expf(-gate));
    }

    template<bool bf16>
    static __device__ unsigned short glu_value(unsigned short x, unsigned short gate)
    {
        const float a = bf16 ? __uint_as_float((unsigned)x << 16) : __half2float(__ushort_as_half(x));
        const float b = bf16 ? __uint_as_float((unsigned)gate << 16) : __half2float(__ushort_as_half(gate));
        const float y = glu_value<bf16>(a, b);
        return bf16 ? (unsigned short)((__float_as_uint(y) + 0x8000u) >> 16) : __half_as_ushort(__float2half_rn(y));
    }

    template<typename T, int lanes, bool bf16>
    static __global__ void glu_kernel(const T* __restrict__ input_blob, T* __restrict__ output_blob, GluLayout layout)
    {
        const unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) * lanes;
        if (i >= layout.count)
            return;

        unsigned src = i;
        unsigned dst = i;
        // Each output run skips its gate and any odd trailing input element.
        if (layout.skip)
            src += (i / layout.run) * layout.skip;
        if (layout.input_padding || layout.output_padding)
        {
            const unsigned q = i / layout.plane;
            src += q * layout.input_padding;
            dst += q * layout.output_padding;
        }

        typedef GluVector<T, lanes> Vec;
        const Vec a = *reinterpret_cast<const Vec*>(input_blob + src);
        const Vec b = *reinterpret_cast<const Vec*>(input_blob + src + layout.gate);
        Vec result;
        #pragma unroll
        for (int j = 0; j < lanes; ++j)
            result.values[j] = glu_value<bf16>(a.values[j], b.values[j]);
        *reinterpret_cast<Vec*>(output_blob + dst) = result;
    }

    template<typename T, bool bf16>
    static void launch_glu(const CudaMat& input_blob, CudaMat& output_blob, const GluLayout& layout, cudaStream_t stream)
    {
        const T* src = static_cast<const T*>(input_blob.gpu_data);
        T* dst = static_cast<T*>(output_blob.gpu_data);
        const unsigned lanes = 16 / sizeof(T);
        const bool aligned_input = input_blob.refcount || ((reinterpret_cast<uintptr_t>(src) & 15u) == 0 && input_blob.cstep % lanes == 0);
        const bool vectorized = aligned_input && (layout.run | layout.skip | layout.gate) % lanes == 0;
        const unsigned threads_per_block = 128;
        const unsigned count = vectorized ? layout.count / lanes : layout.count;
        const unsigned blocks_per_grid = (count - 1) / threads_per_block + 1;
        if (vectorized)
            glu_kernel<T, lanes, bf16><<<blocks_per_grid, threads_per_block, 0, stream>>>(src, dst, layout);
        else
            glu_kernel<T, 1, bf16><<<blocks_per_grid, threads_per_block, 0, stream>>>(src, dst, layout);
    }

    int glu_cuda(const CudaMat& input_blob, CudaMat& output_blob, int slot, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA GLU forward failed  get_stream returned %d", ret);
            return ret;
        }

        const unsigned input_plane = input_blob.w * input_blob.h * input_blob.d;
        const unsigned input_run = slot == 0 ? input_blob.w : slot == 1 ? input_blob.w * input_blob.h : input_plane;
        GluLayout layout = {};
        layout.plane = output_blob.w * output_blob.h * output_blob.d;
        layout.count = layout.plane * output_blob.c;
        layout.run = slot == 0 ? output_blob.w : slot == 1 ? output_blob.w * output_blob.h : layout.plane;
        layout.skip = layout.count == layout.run ? 0 : input_run - layout.run;
        // A channel split pairs whole channels, including the stride between planes.
        layout.gate = slot == 3 ? (unsigned)input_blob.cstep * output_blob.c : layout.run;
        if (output_blob.c > 1)
        {
            layout.input_padding = (unsigned)input_blob.cstep - input_plane;
            layout.output_padding = (unsigned)output_blob.cstep - layout.plane;
        }

        if (input_blob.elemsize == 4u)
            launch_glu<float, false>(input_blob, output_blob, layout, stream);
        else if (opt.use_bf16_storage)
            launch_glu<unsigned short, true>(input_blob, output_blob, layout, stream);
        else
            launch_glu<unsigned short, false>(input_blob, output_blob, layout, stream);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA GLU forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn
#endif // NCNN_CUDA
