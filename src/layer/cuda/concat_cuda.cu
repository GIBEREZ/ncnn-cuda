// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "concat_cuda.h"

#if NCNN_CUDA
#include <stdint.h>

namespace ncnn {

namespace {

const int threads_per_block = 128;

__global__ void concat_channel_pair_kernel(const float4* first, const float4* second, float4* output, int split, int total)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total)
        output[i] = i < split ? first[i] : second[i - split];
}

// Each input contributes runs of adjacent elements at a fixed stride in the output.
// The channel strides additionally account for NCNN's channel-end padding.
struct CopyRegion
{
    const void* src;
    void* dst;
    int count;
    int plane;
    int run;
    int out_run;
    int src_cstep;
    int dst_cstep;
    bool contiguous;
};

const int max_regions = 8;
struct CopyRegions
{
    CopyRegion inputs[max_regions];
};

template<typename T, int lanes>
__global__ void concat_regions_kernel(CopyRegions regions)
{
    const CopyRegion& r = regions.inputs[blockIdx.y];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= r.count / lanes)
        return;

    const T* src = reinterpret_cast<const T*>(r.src);
    T* dst = reinterpret_cast<T*>(r.dst);
    if (r.contiguous)
    {
        dst[i] = src[i];
        return;
    }

    const int q = i / (r.plane / lanes);
    const int spatial = i - q * (r.plane / lanes);
    const int row = spatial / (r.run / lanes);
    const int col = spatial - row * (r.run / lanes);
    dst[q * (r.dst_cstep / lanes) + row * (r.out_run / lanes) + col] = src[q * (r.src_cstep / lanes) + spatial];
}

bool aligned4(const void* ptr)
{
    return (reinterpret_cast<uintptr_t>(ptr) & 15) == 0;
}

} // namespace

static int check_concat_launch()
{
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Concat forward failed  kernel launch failed  %s", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

template<typename Word>
static int concat_words(const std::vector<CudaMat>& inputs, CudaMat& out, int slot, cudaStream_t stream)
{
    Word* output = static_cast<Word*>(out.gpu_data);
    const int lanes = 16 / sizeof(Word);
    const int plane = out.w * out.h * out.d;
    // Channel concatenation preserves padding only between equal-pitch buffers.
    // A partial view may stop at the last valid element, before the final padding.
    const auto whole_channels = [&](const CudaMat& in) {
        return in.cstep == out.cstep && (out.cstep == (size_t)plane
               || (out.refcount && *out.refcount == 1 && in.refcount
                   && out.alloc_bytes == out.cstep * out.c * out.elemsize
                   && in.alloc_bytes >= in.cstep * in.c * in.elemsize));
    };
    if (slot == 3 && inputs.size() == 2 && out.cstep % lanes == 0
            && whole_channels(inputs[0]) && whole_channels(inputs[1])
            && aligned4(inputs[0].gpu_data) && aligned4(inputs[1].gpu_data) && aligned4(output))
    {
        const int split = (int)(out.cstep / lanes) * inputs[0].c;
        const int total = (int)(out.cstep / lanes) * out.c;
        concat_channel_pair_kernel<<<(total - 1) / threads_per_block + 1, threads_per_block, 0, stream>>>(
            static_cast<const float4*>(inputs[0].gpu_data), static_cast<const float4*>(inputs[1].gpu_data),
            reinterpret_cast<float4*>(output), split, total);
        return check_concat_launch();
    }

    const int out_run = slot == 0 ? out.w : slot == 1 ? out.w * out.h : plane;
    int offset = 0;
    for (size_t begin = 0; begin < inputs.size(); begin += max_regions)
    {
        CopyRegions regions = {};
        int count = 0;
        int largest = 0;
        bool vectorized = true;
        for (; count < max_regions && begin + count < inputs.size(); count++)
        {
            const CudaMat& in = inputs[begin + count];
            CopyRegion& r = regions.inputs[count];
            r.src = in.gpu_data;
            r.dst = output + offset;
            r.plane = slot == 3 && whole_channels(in) ? (int)in.cstep : in.w * in.h * in.d;
            r.run = slot == 0 ? in.w : slot == 1 ? in.w * in.h : r.plane;
            r.out_run = out_run;
            r.count = r.plane * in.c;
            r.src_cstep = (int)in.cstep;
            r.dst_cstep = (int)out.cstep;
            r.contiguous = r.plane == r.run && (in.c == 1 || (r.src_cstep == r.plane && r.dst_cstep == r.plane));
            vectorized = vectorized && (r.run % lanes == 0) && (out_run % lanes == 0)
                         && (r.src_cstep % lanes == 0) && (r.dst_cstep % lanes == 0)
                         && aligned4(r.src) && aligned4(r.dst);
            largest = std::max(largest, r.count);
            offset += slot == 3 ? in.c * r.dst_cstep : r.run;
        }

        const int work = vectorized ? largest / lanes : largest;
        const dim3 blocks_per_grid((work - 1) / threads_per_block + 1, count);
        if (vectorized)
            concat_regions_kernel<float4, lanes><<<blocks_per_grid, threads_per_block, 0, stream>>>(regions);
        else
            concat_regions_kernel<Word, 1><<<blocks_per_grid, threads_per_block, 0, stream>>>(regions);
        const int ret = check_concat_launch();
        if (ret != 0)
            return ret;
    }

    return 0;
}

int concat_cuda(const std::vector<CudaMat>& inputs, CudaMat& out, int slot, CudaCompute& cmd, const Option& opt)
{
    cudaStream_t stream = nullptr;
    const int ret = cmd.get_stream(stream);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA Concat forward failed  get_stream returned %d", ret);
        return ret;
    }

    return out.elemsize == 2u ? concat_words<unsigned short>(inputs, out, slot, stream)
                              : concat_words<float>(inputs, out, slot, stream);
}

} // namespace ncnn
#endif // NCNN_CUDA
