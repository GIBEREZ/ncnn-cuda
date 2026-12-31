// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "concat_cuda.h"

#if NCNN_CUDA
#include <stdint.h>

namespace ncnn {

namespace {

__global__ void concat_pair_kernel(const uint4* first, const uint4* second, uint4* output, int split, int total)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total)
        output[i] = i < split ? first[i] : second[i - split];
}

// Prefix sums in 16-byte units for a small number of dense input rows.
struct ConcatRows
{
    const uint4* src[4];
    unsigned end[4];
};

template<int N>
__global__ void concat_rows_kernel(ConcatRows rows, uint4* output)
{
    const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned y = blockIdx.y;
    const unsigned width = rows.end[N - 1];
    if (x >= width)
        return;

    const uint4* src = rows.src[0];
    unsigned index = y * rows.end[0] + x;
    #pragma unroll
    for (int i = 1; i < N; i++)
    {
        if (x >= rows.end[i - 1])
        {
            src = rows.src[i];
            index = y * (rows.end[i] - rows.end[i - 1]) + (x - rows.end[i - 1]);
        }
    }
    output[y * width + x] = src[index];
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
    unsigned run_mul;
    unsigned plane_mul;
};

const int max_regions = 8;
struct CopyRegions
{
    CopyRegion inputs[max_regions];
};

// With mul = floor((2^32 - 1) / stride), the high product is at most
// one below the exact quotient. Correct it before computing either offset.
__device__ __forceinline__ unsigned concat_index(unsigned i, unsigned stride, unsigned mul)
{
    const unsigned q = __umulhi(i, mul);
    return q + (i - q * stride >= stride);
}

template<typename T, int lanes>
__global__ void concat_regions_kernel(CopyRegions regions)
{
    const CopyRegion& r = regions.inputs[blockIdx.y];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= r.count / lanes)
        return;

    const T* src = reinterpret_cast<const T*>(r.src);
    T* dst = reinterpret_cast<T*>(r.dst);
    if (!r.run_mul)
    {
        dst[i] = src[i];
        return;
    }

    unsigned spatial = i * lanes;
    unsigned src_index = i;
    unsigned dst_index = i;
    if (r.plane_mul)
    {
        const unsigned q = concat_index(spatial, r.plane, r.plane_mul);
        spatial -= q * r.plane;
        src_index += q * ((r.src_cstep - r.plane) / lanes);
        dst_index += q * ((r.dst_cstep - r.plane) / lanes);
    }
    const unsigned row = concat_index(spatial, r.run, r.run_mul);
    dst[dst_index + row * ((r.out_run - r.run) / lanes)] = src[src_index];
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
    const int threads_per_block = 128;
    const int plane = out.w * out.h * out.d;
    // Channel concatenation preserves padding only between equal-pitch buffers.
    // A partial view may stop at the last valid element, before the final padding.
    const auto whole_channels = [&](const CudaMat& in) {
        return in.cstep == out.cstep && (out.cstep == (size_t)plane
               || (out.refcount && *out.refcount == 1 && in.refcount
                   && out.alloc_bytes == out.cstep * out.c * out.elemsize
                   && in.alloc_bytes >= in.cstep * in.c * in.elemsize));
    };
    // A pair of stacked matrices is contiguous just like two channel groups,
    // except that matrix padding must be excluded from the split point.
    if (inputs.size() == 2 && (slot == 3 || (out.dims == 2 && slot == 1))
            && aligned4(inputs[0].gpu_data) && aligned4(inputs[1].gpu_data) && aligned4(output))
    {
        const int split = slot == 3 ? (int)out.cstep * inputs[0].c : out.w * inputs[0].h;
        const int total = slot == 3 ? (int)out.cstep * out.c : plane;
        if (split % lanes == 0 && total % lanes == 0
                && (slot != 3 || (whole_channels(inputs[0]) && whole_channels(inputs[1]))))
        {
            concat_pair_kernel<<<(total / lanes - 1) / threads_per_block + 1, threads_per_block, 0, stream>>>(
                static_cast<const uint4*>(inputs[0].gpu_data), static_cast<const uint4*>(inputs[1].gpu_data),
                static_cast<uint4*>(out.gpu_data), split / lanes, total / lanes);
            return check_concat_launch();
        }
    }

    // For wide matrices, cover the output once instead of sizing every input
    // to the widest one. Short rows use the flattened grid below.
    if (out.dims == 2 && slot == 0 && inputs.size() >= 2 && inputs.size() <= 4
            && out.h <= 65535 && out.w >= lanes * threads_per_block && aligned4(output))
    {
        ConcatRows spans = {};
        int width = 0;
        size_t i = 0;
        for (; i < inputs.size(); i++)
        {
            const CudaMat& in = inputs[i];
            if (in.w % lanes != 0 || !aligned4(in.gpu_data))
                break;
            width += in.w / lanes;
            spans.src[i] = static_cast<const uint4*>(in.gpu_data);
            spans.end[i] = width;
        }
        if (i == inputs.size())
        {
            const dim3 blocks_per_grid((width - 1) / threads_per_block + 1, out.h);
            uint4* dst = static_cast<uint4*>(out.gpu_data);
            if (i == 2)
                concat_rows_kernel<2><<<blocks_per_grid, threads_per_block, 0, stream>>>(spans, dst);
            else if (i == 3)
                concat_rows_kernel<3><<<blocks_per_grid, threads_per_block, 0, stream>>>(spans, dst);
            else
                concat_rows_kernel<4><<<blocks_per_grid, threads_per_block, 0, stream>>>(spans, dst);
            return check_concat_launch();
        }
    }

    const int out_run = slot == 0 ? out.w : slot == 1 ? out.w * out.h : plane;
    int offset = 0;
    for (size_t begin = 0; begin < inputs.size(); begin += max_regions)
    {
        CopyRegions regions = {};
        int count = 0;
        int largest = 0;
        uintptr_t alignment = 0;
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
            const bool contiguous = r.plane == r.run && (in.c == 1 || (r.src_cstep == r.plane && r.dst_cstep == r.plane));
            if (!contiguous)
            {
                r.run_mul = UINT32_MAX / r.run;
                if (in.c > 1 && (r.src_cstep != r.plane || r.dst_cstep != plane))
                    r.plane_mul = UINT32_MAX / r.plane;
            }
            alignment |= reinterpret_cast<uintptr_t>(r.src) | reinterpret_cast<uintptr_t>(r.dst)
                         | (r.run | out_run | r.src_cstep | r.dst_cstep) * sizeof(Word);
            largest = std::max(largest, r.count);
            offset += slot == 3 ? in.c * r.dst_cstep : r.run;
        }

        const int width = (alignment & 15) == 0 ? lanes : (alignment & 7) == 0 ? 8 / sizeof(Word)
                                                       : (alignment & 3) == 0 ? 4 / sizeof(Word) : 1;
        const dim3 blocks_per_grid((largest / width - 1) / threads_per_block + 1, count);
        if (width == lanes)
            concat_regions_kernel<uint4, lanes><<<blocks_per_grid, threads_per_block, 0, stream>>>(regions);
        else if (width == 8 / sizeof(Word))
            concat_regions_kernel<uint2, 8 / sizeof(Word)><<<blocks_per_grid, threads_per_block, 0, stream>>>(regions);
        else if (width == 4 / sizeof(Word))
            concat_regions_kernel<unsigned, 4 / sizeof(Word)><<<blocks_per_grid, threads_per_block, 0, stream>>>(regions);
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

    if (out.elemsize == 1u)
        return concat_words<unsigned char>(inputs, out, slot, stream);
    return out.elemsize == 2u ? concat_words<unsigned short>(inputs, out, slot, stream)
                              : concat_words<float>(inputs, out, slot, stream);
}

} // namespace ncnn
#endif // NCNN_CUDA
