// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "padding_cuda.h"

#if NCNN_CUDA
#include <cuda_runtime.h>

namespace ncnn {

struct PaddingShape
{
    int w;
    int h;
    int d;
    int c;
    size_t cstep;
};

template<int type>
__device__ static int border_index(int index, int size)
{
    if (type == 1)
        return min(max(index, 0), size - 1);

    const int edge = size - 1;
    return edge - abs(abs(index) - edge);
}

template<typename T, typename P, int type>
__global__ static void padding_kernel(const T* input, T* output, PaddingShape in, PaddingShape out,
                                      int left, int top, int pad_depth, int pad_channels,
                                      T value, const P* per_channel_values)
{
    const int index = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int channel_size = out.w * out.h * out.d;
    if (index >= channel_size * out.c)
        return;

    const int q = index / channel_size;
    const int spatial = index - q * channel_size;
    const int row = spatial / out.w;
    int x = spatial - row * out.w - left;
    int y = row % out.h - top;
    int z = row / out.h - pad_depth;
    int c = q - pad_channels;
    const size_t dst = q * out.cstep + spatial;

    if (type == 0)
    {
        if ((unsigned int)x >= (unsigned int)in.w || (unsigned int)y >= (unsigned int)in.h
                || (unsigned int)z >= (unsigned int)in.d || (unsigned int)c >= (unsigned int)in.c)
        {
            output[dst] = static_cast<T>(per_channel_values ? per_channel_values[q] : value);
            return;
        }
    }
    else
    {
        x = border_index<type>(x, in.w);
        y = border_index<type>(y, in.h);
        z = border_index<type>(z, in.d);
        c = border_index<type>(c, in.c);
    }

    output[dst] = input[c * in.cstep + ((size_t)z * in.h + y) * in.w + x];
}

// Dense channel-only padding is one contiguous copy surrounded by a scalar fill.
template<typename T>
__global__ static void padding_channels_kernel(const T* input, T* output, unsigned int input_start,
                                               unsigned int input_count, unsigned int output_count, T value)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < output_count)
    {
        const unsigned int src = i - input_start;
        output[i] = src < input_count ? input[src] : value;
    }
}

template<typename T, typename P>
static void launch_padding(const CudaMat& input_blob, CudaMat& output_blob, int left, int top, int front,
                           int type, T value, const P* per_channel_values, cudaStream_t stream)
{
    const PaddingShape in = {input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.cstep};
    const PaddingShape out = {output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.cstep};
    const T* input = static_cast<const T*>(input_blob.gpu_data);
    T* output = static_cast<T*>(output_blob.gpu_data);
    const int pad_depth = input_blob.dims == 4 ? front : 0;
    const int pad_channels = input_blob.dims == 3 ? front : 0;
    // CudaMat::create bounds cstep * c by INT_MAX, including channel alignment.
    const int total = out.w * out.h * out.d * out.c;
    const int threads = 128;
    const int blocks = (total - 1) / threads + 1;

    const size_t plane = (size_t)in.w * in.h;
    if (type == 0 && !per_channel_values && input_blob.dims == 3 && left == 0 && top == 0
            && out.w == in.w && out.h == in.h && in.cstep == plane && out.cstep == plane
            && front >= 0 && front <= out.c - in.c)
    {
        padding_channels_kernel<<<blocks, threads, 0, stream>>>(input, output, (unsigned int)(front * plane),
                                                     (unsigned int)(in.c * plane), (unsigned int)total, static_cast<T>(value));
        return;
    }

    if (type == 0)
        padding_kernel<T, P, 0><<<blocks, threads, 0, stream>>>(input, output, in, out, left, top, pad_depth, pad_channels, value, per_channel_values);
    else if (type == 1)
        padding_kernel<T, P, 1><<<blocks, threads, 0, stream>>>(input, output, in, out, left, top, pad_depth, pad_channels, T(), 0);
    else
        padding_kernel<T, P, 2><<<blocks, threads, 0, stream>>>(input, output, in, out, left, top, pad_depth, pad_channels, T(), 0);
}

int padding_cuda(const CudaMat& input_blob, CudaMat& output_blob, int left, int top, int front,
                  int type, float value, unsigned short value16, const void* per_channel_values, CudaCompute& cmd, const Option& opt)
{
    cudaStream_t stream = nullptr;
    const int stream_ret = cmd.get_stream(stream);
    if (stream_ret != 0)
    {
        NCNN_LOGE("  *  CUDA Padding forward failed  get_stream returned %d", stream_ret);
        return stream_ret;
    }

    if (input_blob.elemsize == sizeof(float))
        launch_padding<float>(input_blob, output_blob, left, top, front, type, value, static_cast<const float*>(per_channel_values), stream);
    else if (input_blob.elemsize == 2u)
        launch_padding<unsigned short>(input_blob, output_blob, left, top, front, type, value16, static_cast<const unsigned short*>(per_channel_values), stream);
    else
        launch_padding<signed char>(input_blob, output_blob, left, top, front, type, value, static_cast<const float*>(per_channel_values), stream);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Padding forward failed  kernel launch failed  %s", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
