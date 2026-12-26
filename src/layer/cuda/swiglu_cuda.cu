// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "swiglu_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>

namespace ncnn {

template<bool bf16, bool standard>
static __device__ __forceinline__ float swiglu_scalar(float g, float u, float sigmoid_scale, float up_offset, float limit)
{
    if (standard)
        return __fdividef(g, 1.f + __expf(-g)) * u;

    if (limit > 0.f)
    {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }

    return __fdividef(g, 1.f + __expf(-sigmoid_scale * g)) * (u + up_offset);
}

template<bool bf16, bool standard>
static __device__ __forceinline__ unsigned short swiglu_scalar(unsigned short gbits, unsigned short ubits,
                                                               float sigmoid_scale, float up_offset, float limit)
{
    const float g = bf16 ? __uint_as_float((unsigned int)gbits << 16) : __half2float(__ushort_as_half(gbits));
    const float u = bf16 ? __uint_as_float((unsigned int)ubits << 16) : __half2float(__ushort_as_half(ubits));
    const float y = swiglu_scalar<bf16, standard>(g, u, sigmoid_scale, up_offset, limit);
    return bf16 ? (unsigned short)((__float_as_uint(y) + 0x8000u) >> 16) : __half_as_ushort(__float2half_rn(y));
}

template<typename T>
struct alignas(16) SwiGLUVector
{
    T v[16 / sizeof(T)];
};

template<bool bf16, bool standard, typename T>
static __global__ void swiglu_contiguous_kernel(const SwiGLUVector<T>* gate, const SwiGLUVector<T>* up,
                                                SwiGLUVector<T>* output, int count,
                                                float sigmoid_scale, float up_offset, float limit)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    const SwiGLUVector<T> g = gate[i];
    const SwiGLUVector<T> u = up[i];
    SwiGLUVector<T> result;
    #pragma unroll
    for (int k = 0; k < 16 / sizeof(T); k++)
        result.v[k] = swiglu_scalar<bf16, standard>(g.v[k], u.v[k], sigmoid_scale, up_offset, limit);
    output[i] = result;
}

template<bool bf16, typename T>
static __global__ void swiglu_channel_kernel(const T* gate, const T* up, T* output, int channel_size, int channels,
                                             size_t gate_step, size_t up_step, size_t output_step,
                                             float sigmoid_scale, float up_offset, float limit)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= channel_size)
        return;

    for (size_t q = blockIdx.y; q < channels; q += gridDim.y)
        output[q * output_step + i] = swiglu_scalar<bf16, false>(gate[q * gate_step + i], up[q * up_step + i],
                                                                 sigmoid_scale, up_offset, limit);
}

template<typename T, bool bf16>
static int swiglu_launch(const CudaMat& gate, const CudaMat& up, CudaMat& output_blob, int channel_size,
                         float sigmoid_scale, float up_offset, float limit, cudaStream_t stream)
{
    // Only full tensors with matching layouts can safely include the alignment gaps.
    const size_t stride = alignSize((size_t)channel_size * sizeof(T), 16) / sizeof(T);
    const size_t bytes = stride * gate.c * sizeof(T);
    const auto full = [=](const CudaMat& m) { return m.refcount && m.cstep == stride && m.alloc_bytes >= bytes; };
    if (full(gate) && full(up) && full(output_blob))
    {
        typedef SwiGLUVector<T> Vec;
        const Vec* g = static_cast<const Vec*>(gate.gpu_data);
        const Vec* u = static_cast<const Vec*>(up.gpu_data);
        Vec* dst = static_cast<Vec*>(output_blob.gpu_data);
        const int count = (int)(bytes / sizeof(Vec));
        const int threads_per_block = count < 16384 ? 64 : 128;
        const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
        if (sigmoid_scale == 1.f && up_offset == 0.f && limit <= 0.f)
            swiglu_contiguous_kernel<bf16, true><<<blocks_per_grid, threads_per_block, 0, stream>>>(g, u, dst, count, sigmoid_scale, up_offset, limit);
        else
            swiglu_contiguous_kernel<bf16, false><<<blocks_per_grid, threads_per_block, 0, stream>>>(g, u, dst, count, sigmoid_scale, up_offset, limit);
    }
    else
    {
        // External buffers and subviews need only scalar alignment and may end at the last valid element.
        const int threads_per_block = 128;
        const dim3 blocks_per_grid(1 + (channel_size - 1) / threads_per_block, gate.c < 65535 ? gate.c : 65535);
        swiglu_channel_kernel<bf16><<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<const T*>(gate.gpu_data), static_cast<const T*>(up.gpu_data), static_cast<T*>(output_blob.gpu_data),
            channel_size, gate.c, gate.cstep, up.cstep, output_blob.cstep, sigmoid_scale, up_offset, limit);
    }

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA SwiGLU forward failed  kernel launch error %s", cudaGetErrorString(err));
        return -1;
    }

    return 0;
}

int swiglu_cuda(const CudaMat& gate, const CudaMat& up, CudaMat& output_blob, float sigmoid_scale, float up_offset, float activation_limit, CudaCompute& cmd, const Option& opt)
{
    cudaStream_t stream = nullptr;
    const int ret = cmd.get_stream(stream);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA SwiGLU forward failed  get_stream returned %d", ret);
        return ret;
    }

    const int channel_size = gate.w * gate.h * gate.d;
    if (channel_size <= 0 || gate.c <= 0 || gate.cstep < (size_t)channel_size
        || up.cstep < (size_t)channel_size || output_blob.cstep < (size_t)channel_size)
    {
        NCNN_LOGE("  *  CUDA SwiGLU forward failed  invalid channel layout");
        return -1;
    }

    if (gate.elemsize == 4u)
        return swiglu_launch<float, false>(gate, up, output_blob, channel_size, sigmoid_scale, up_offset, activation_limit, stream);
    if (opt.use_bf16_storage)
        return swiglu_launch<unsigned short, true>(gate, up, output_blob, channel_size, sigmoid_scale, up_offset, activation_limit, stream);
    return swiglu_launch<unsigned short, false>(gate, up, output_blob, channel_size, sigmoid_scale, up_offset, activation_limit, stream);
}

} // namespace ncnn

#endif // NCNN_CUDA
