// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "reduction_cuda.h"

#if NCNN_CUDA
#include <cuda_fp16.h>
#include <float.h>

namespace ncnn {

static int reduction_check_launch()
{
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Reduction forward failed  kernel launch failed  %s", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

// The reduction and its partial sums always use FP32, as in the Vulkan shader.
template<bool bf16>
struct ReductionStorage16
{
    unsigned short bits;

    __device__ operator float() const
    {
        if (bf16)
            return __uint_as_float((unsigned int)bits << 16);
        return __half2float(__ushort_as_half(bits));
    }

    __device__ void operator=(float x)
    {
        bits = bf16 ? (unsigned short)((__float_as_uint(x) + 0x8000u) >> 16)
                    : __half_as_ushort(__float2half_rn(x));
    }
};

enum ReductionCudaOp
{
    ReductionCudaOp_SUM = Reduction::ReductionOp_SUM,
    ReductionCudaOp_ASUM = Reduction::ReductionOp_ASUM,
    ReductionCudaOp_SUMSQ = Reduction::ReductionOp_SUMSQ,
    ReductionCudaOp_MEAN = Reduction::ReductionOp_MEAN,
    ReductionCudaOp_MAX = Reduction::ReductionOp_MAX,
    ReductionCudaOp_MIN = Reduction::ReductionOp_MIN,
    ReductionCudaOp_PROD = Reduction::ReductionOp_PROD,
    ReductionCudaOp_L1 = Reduction::ReductionOp_L1,
    ReductionCudaOp_L2 = Reduction::ReductionOp_L2,
    ReductionCudaOp_LogSum = Reduction::ReductionOp_LogSum,
    ReductionCudaOp_LogSumExp = Reduction::ReductionOp_LogSumExp
};

struct ReductionCudaParam
{
    int op;
    int dims;

    int in_w;
    int in_h;
    int in_d;
    int in_c;
    int in_cstep;

    int out_dims;
    int out_w;
    int out_h;
    int out_d;
    int out_c;
    int out_cstep;
    int out_total;

    int reduce_w;
    int reduce_h;
    int reduce_d;
    int reduce_c;
    int reduce_size;
    int element_stride;
    size_t block_stride;

    int map_w;
    int map_h;
    int map_d;
    int map_c;

    float coeff;
};

template<int OP>
static __device__ __forceinline__ float reduction_cuda_init()
{
    if constexpr (OP == ReductionCudaOp_MAX)
        return -FLT_MAX;
    if constexpr (OP == ReductionCudaOp_MIN)
        return FLT_MAX;
    if constexpr (OP == ReductionCudaOp_PROD)
        return 1.f;
    return 0.f;
}

template<int OP>
static __device__ __forceinline__ float reduction_cuda_apply(float acc, float v)
{
    if constexpr (OP == ReductionCudaOp_ASUM || OP == ReductionCudaOp_L1)
        return acc + fabsf(v);
    if constexpr (OP == ReductionCudaOp_SUMSQ || OP == ReductionCudaOp_L2)
        return acc + v * v;
    if constexpr (OP == ReductionCudaOp_MAX)
        return acc > v ? acc : v;
    if constexpr (OP == ReductionCudaOp_MIN)
        return acc < v ? acc : v;
    if constexpr (OP == ReductionCudaOp_PROD)
        return acc * v;
    return acc + v;
}

template<int OP>
static __device__ __forceinline__ float reduction_cuda_combine(float a, float b)
{
    if constexpr (OP == ReductionCudaOp_MAX)
        return a > b ? a : b;
    if constexpr (OP == ReductionCudaOp_MIN)
        return a < b ? a : b;
    if constexpr (OP == ReductionCudaOp_PROD)
        return a * b;
    return a + b;
}

template<int OP>
static __device__ __forceinline__ float reduction_cuda_warp_reduce(float value)
{
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        const float other = __shfl_down_sync(0xffffffffu, value, offset);
        value = reduction_cuda_combine<OP>(value, other);
    }

    return value;
}

template<int OP>
static __device__ __forceinline__ float reduction_cuda_block_reduce(float value, float* warp_values)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warp_count = (blockDim.x + 31) >> 5;

    value = reduction_cuda_warp_reduce<OP>(value);
    if (lane == 0)
        warp_values[warp] = value;
    __syncthreads();

    if (warp == 0)
    {
        value = lane < warp_count ? warp_values[lane] : reduction_cuda_init<OP>();
        value = reduction_cuda_warp_reduce<OP>(value);
        if (lane == 0)
            warp_values[0] = value;
    }
    __syncthreads();

    return warp_values[0];
}

template<int OP>
static __device__ __forceinline__ float reduction_cuda_finalize(float value, float coeff)
{
    if constexpr (OP == ReductionCudaOp_LogSum)
        value = logf(value);
    if constexpr (OP == ReductionCudaOp_L2)
        value = sqrtf(value < FLT_MIN ? 0.f : value);

    return coeff == 1.f ? value : value * coeff;
}

static __device__ __forceinline__ void reduction_cuda_decode_output(int index, const ReductionCudaParam& p,
                                                                    int& ow, int& oh, int& od, int& oc)
{
    ow = 0;
    oh = 0;
    od = 0;
    oc = 0;

    if (p.out_dims == 1)
    {
        ow = index;
    }
    else if (p.out_dims == 2)
    {
        ow = index % p.out_w;
        oh = index / p.out_w;
    }
    else if (p.out_dims == 3)
    {
        ow = index % p.out_w;
        const int t = index / p.out_w;
        oh = t % p.out_h;
        oc = t / p.out_h;
    }
    else
    {
        ow = index % p.out_w;
        const int t0 = index / p.out_w;
        oh = t0 % p.out_h;
        const int t1 = t0 / p.out_h;
        od = t1 % p.out_d;
        oc = t1 / p.out_d;
    }
}

static __device__ __forceinline__ int reduction_cuda_input_base(int ow, int oh, int od, int oc,
                                                                const ReductionCudaParam& p)
{
    int coordinate[4] = {0, 0, 0, 0};
    if (p.map_w >= 0)
        coordinate[p.map_w] = ow;
    if (p.map_h >= 0)
        coordinate[p.map_h] = oh;
    if (p.map_d >= 0)
        coordinate[p.map_d] = od;
    if (p.map_c >= 0)
        coordinate[p.map_c] = oc;

    return coordinate[0] * p.in_cstep
           + coordinate[1] * p.in_h * p.in_w
           + coordinate[2] * p.in_w
           + coordinate[3];
}

static __device__ __forceinline__ int reduction_cuda_output_offset(int ow, int oh, int od, int oc,
                                                                   const ReductionCudaParam& p)
{
    if (p.out_dims == 1)
        return ow;
    if (p.out_dims == 2)
        return oh * p.out_w + ow;
    if (p.out_dims == 3)
        return oc * p.out_cstep + oh * p.out_w + ow;

    return oc * p.out_cstep + od * p.out_h * p.out_w + oh * p.out_w + ow;
}

template<int OP, typename T>
__global__ void reduction_contiguous_kernel(const T* __restrict__ input_blob,
                                                 T* __restrict__ output_blob, ReductionCudaParam p)
{
    __shared__ float warp_values[32];

    const int output_index = blockIdx.x;
    if (output_index >= p.out_total)
        return;

    int ow, oh, od, oc;
    reduction_cuda_decode_output(output_index, p, ow, oh, od, oc);

    const int input_base = reduction_cuda_input_base(ow, oh, od, oc, p);
    const int output_offset = reduction_cuda_output_offset(ow, oh, od, oc, p);

    float acc = reduction_cuda_init<OP>();
    for (int i = threadIdx.x; i < p.reduce_size; i += blockDim.x)
        acc = reduction_cuda_apply<OP>(acc, input_blob[input_base + i]);

    acc = reduction_cuda_block_reduce<OP>(acc, warp_values);
    if (threadIdx.x == 0)
        output_blob[output_offset] = reduction_cuda_finalize<OP>(acc, p.coeff);
}

static __device__ __forceinline__ int reduction_cuda_strided_offset(int index, const ReductionCudaParam& p)
{
    int offset = 0;
    if (p.reduce_w)
    {
        offset = index % p.in_w;
        index /= p.in_w;
    }
    if (p.reduce_h)
    {
        offset += (index % p.in_h) * p.in_w;
        index /= p.in_h;
    }
    if (p.dims == 4 && p.reduce_d)
    {
        offset += (index % p.in_d) * (p.in_w * p.in_h);
        index /= p.in_d;
    }
    if (p.dims >= 3 && p.reduce_c)
        offset += index * p.in_cstep;
    return offset;
}

template<int OP, bool LogMax>
static __device__ __forceinline__ float reduction_cuda_strided_apply(float acc, float value, float shift)
{
    if constexpr (LogMax)
        return fmaxf(acc, value);
    if constexpr (OP == ReductionCudaOp_LogSumExp)
        return acc + expf(value - shift);
    return reduction_cuda_apply<OP>(acc, value);
}

template<int OP, bool LogMax, typename T>
static __device__ __forceinline__ float reduction_cuda_strided_accumulate(const T* input, const ReductionCudaParam& p, float shift)
{
    float acc = reduction_cuda_init<OP>();
    if (threadIdx.x >= p.reduce_size)
        return acc;

    if (p.block_stride)
    {
        // Keep the same lane assignment and FP32 accumulation order as the general path.
        size_t offset = p.element_stride ? threadIdx.x * p.element_stride : reduction_cuda_strided_offset(threadIdx.x, p);
        #pragma unroll 4
        for (int t = threadIdx.x; t < p.reduce_size; t += blockDim.x, offset += p.block_stride)
            acc = reduction_cuda_strided_apply<OP, LogMax>(acc, input[offset], shift);
    }
    else
    {
        for (int t = threadIdx.x; t < p.reduce_size; t += blockDim.x)
            acc = reduction_cuda_strided_apply<OP, LogMax>(acc, input[reduction_cuda_strided_offset(t, p)], shift);
    }
    return acc;
}

template<int OP, typename T>
__global__ void reduction_strided_kernel(const T* __restrict__ input_blob,
                                         T* __restrict__ output_blob, ReductionCudaParam p)
{
    __shared__ float warp_values[32];

    const int output_index = blockIdx.x;
    if (output_index >= p.out_total)
        return;

    int ow, oh, od, oc;
    reduction_cuda_decode_output(output_index, p, ow, oh, od, oc);

    const int input_base = reduction_cuda_input_base(ow, oh, od, oc, p);
    const int output_offset = reduction_cuda_output_offset(ow, oh, od, oc, p);

    float shift = 0.f;
    if constexpr (OP == ReductionCudaOp_LogSumExp)
    {
        __shared__ float warp_maxima[32];
        shift = reduction_cuda_strided_accumulate<ReductionCudaOp_MAX, true>(input_blob + input_base, p, 0.f);
        shift = reduction_cuda_block_reduce<ReductionCudaOp_MAX>(shift, warp_maxima);
    }

    float acc = reduction_cuda_strided_accumulate<OP, false>(input_blob + input_base, p, shift);
    acc = reduction_cuda_block_reduce<OP>(acc, warp_values);
    if (threadIdx.x == 0)
    {
        if constexpr (OP == ReductionCudaOp_LogSumExp)
            acc = shift + logf(acc);
        output_blob[output_offset] = reduction_cuda_finalize<OP>(acc, p.coeff);
    }
}

template<int OP, typename T>
__global__ void reduction_multiblock_partial_kernel(const T* __restrict__ input_blob,
                                                         float* __restrict__ partials, int reduce_size)
{
    __shared__ float warp_values[32];

    float acc = reduction_cuda_init<OP>();
    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < reduce_size; i += stride)
        acc = reduction_cuda_apply<OP>(acc, input_blob[i]);

    acc = reduction_cuda_block_reduce<OP>(acc, warp_values);
    if (threadIdx.x == 0)
        partials[blockIdx.x] = acc;
}

template<int OP, typename T>
__global__ void reduction_multiblock_final_kernel(const float* __restrict__ partials,
                                                       T* __restrict__ output_blob, int partial_count, float coeff)
{
    __shared__ float warp_values[32];

    float acc = reduction_cuda_init<OP>();
    for (int i = threadIdx.x; i < partial_count; i += blockDim.x)
        acc = reduction_cuda_combine<OP>(acc, partials[i]);

    acc = reduction_cuda_block_reduce<OP>(acc, warp_values);
    if (threadIdx.x == 0)
        output_blob[0] = reduction_cuda_finalize<OP>(acc, coeff);
}

template<typename T>
__global__ void reduction_logsumexp_contiguous_kernel(const T* __restrict__ input_blob,
                                                           T* __restrict__ output_blob, ReductionCudaParam p)
{
    __shared__ float warp_values[32];

    const int output_index = blockIdx.x;
    if (output_index >= p.out_total)
        return;

    int ow, oh, od, oc;
    reduction_cuda_decode_output(output_index, p, ow, oh, od, oc);

    const int input_base = reduction_cuda_input_base(ow, oh, od, oc, p);
    const int output_offset = reduction_cuda_output_offset(ow, oh, od, oc, p);

    float max_value = -FLT_MAX;
    for (int i = threadIdx.x; i < p.reduce_size; i += blockDim.x)
        max_value = fmaxf(max_value, input_blob[input_base + i]);
    max_value = reduction_cuda_block_reduce<ReductionCudaOp_MAX>(max_value, warp_values);

    float sum = 0.f;
    for (int i = threadIdx.x; i < p.reduce_size; i += blockDim.x)
        sum += expf(input_blob[input_base + i] - max_value);
    sum = reduction_cuda_block_reduce<ReductionCudaOp_SUM>(sum, warp_values);

    if (threadIdx.x == 0)
        output_blob[output_offset] = (max_value + logf(sum)) * p.coeff;
}

static int reduction_cuda_block_size(int reduce_size)
{
    if (reduce_size <= 64)
        return 32;
    if (reduce_size <= 256)
        return 64;
    if (reduce_size <= 1024)
        return 128;
    return 256;
}

static void reduction_cuda_prepare_strides(ReductionCudaParam& p)
{
    // Fold consecutive reduced axes. A gap (unreduced axis or channel padding)
    // advances by a fixed amount only if every block step crosses whole groups.
    const int sizes[] = {p.in_w, p.in_h, p.in_d, p.in_c};
    const int strides[] = {1, p.in_w, p.in_w * p.in_h, p.in_cstep};
    const int reduced[] = {p.reduce_w, p.reduce_h, p.reduce_d, p.reduce_c};
    const int threads_per_block = reduction_cuda_block_size(p.reduce_size);
    int group = 1;
    size_t extent = 0;
    for (int i = 0; i < 4; i++)
    {
        if (!reduced[i] || sizes[i] <= 1)
            continue;

        if ((size_t)strides[i] != extent)
        {
            if (threads_per_block % group != 0)
            {
                p.block_stride = 0;
                return;
            }
            if (group == 1)
                p.element_stride = strides[i];
            else if (group < threads_per_block)
                p.element_stride = 0; // decode the first offset once per lane
            p.block_stride = (size_t)(threads_per_block / group) * strides[i];
        }
        extent = (size_t)sizes[i] * strides[i];
        group *= sizes[i];
    }
}

template<int OP, typename T>
static int reduction_cuda_launch(const T* input_blob, T* output_blob, const ReductionCudaParam& p, bool contiguous)
{
    // clang-format off
    const int block_size = reduction_cuda_block_size(p.reduce_size);
    if (contiguous)
        reduction_contiguous_kernel<OP><<<p.out_total, block_size>>>(input_blob, output_blob, p);
    else
        reduction_strided_kernel<OP><<<p.out_total, block_size>>>(input_blob, output_blob, p);
    // clang-format on

    return reduction_check_launch();
}

template<typename T>
static int reduction_cuda_launch(int op, const T* input_blob, T* output_blob, const ReductionCudaParam& p, bool contiguous)
{
    if (op == ReductionCudaOp_LogSumExp)
    {
        // clang-format off
        const int block_size = reduction_cuda_block_size(p.reduce_size);
        if (contiguous)
            reduction_logsumexp_contiguous_kernel<<<p.out_total, block_size>>>(input_blob, output_blob, p);
        else
            reduction_strided_kernel<ReductionCudaOp_LogSumExp><<<p.out_total, block_size>>>(input_blob, output_blob, p);
        // clang-format on

        return reduction_check_launch();
    }

    switch (op)
    {
    case ReductionCudaOp_SUM:
        return reduction_cuda_launch<ReductionCudaOp_SUM>(input_blob, output_blob, p, contiguous);
    case ReductionCudaOp_ASUM:
        return reduction_cuda_launch<ReductionCudaOp_ASUM>(input_blob, output_blob, p, contiguous);
    case ReductionCudaOp_SUMSQ:
        return reduction_cuda_launch<ReductionCudaOp_SUMSQ>(input_blob, output_blob, p, contiguous);
    case ReductionCudaOp_MEAN:
        return reduction_cuda_launch<ReductionCudaOp_MEAN>(input_blob, output_blob, p, contiguous);
    case ReductionCudaOp_MAX:
        return reduction_cuda_launch<ReductionCudaOp_MAX>(input_blob, output_blob, p, contiguous);
    case ReductionCudaOp_MIN:
        return reduction_cuda_launch<ReductionCudaOp_MIN>(input_blob, output_blob, p, contiguous);
    case ReductionCudaOp_PROD:
        return reduction_cuda_launch<ReductionCudaOp_PROD>(input_blob, output_blob, p, contiguous);
    case ReductionCudaOp_L1:
        return reduction_cuda_launch<ReductionCudaOp_L1>(input_blob, output_blob, p, contiguous);
    case ReductionCudaOp_L2:
        return reduction_cuda_launch<ReductionCudaOp_L2>(input_blob, output_blob, p, contiguous);
    case ReductionCudaOp_LogSum:
        return reduction_cuda_launch<ReductionCudaOp_LogSum>(input_blob, output_blob, p, contiguous);
    default:
        return -1;
    }
}

template<int OP, typename T>
static int reduction_cuda_launch_multiblock(const T* input_blob, T* output_blob,
                                            float* partials, int reduce_size, int partial_count, float coeff)
{
    // clang-format off
    const int block_size = 256;
    reduction_multiblock_partial_kernel<OP><<<partial_count, block_size>>>(
        input_blob, partials, reduce_size);
    reduction_multiblock_final_kernel<OP><<<1, block_size>>>(
        partials, output_blob, partial_count, coeff);
    // clang-format on

    return reduction_check_launch();
}

template<typename T>
static int reduction_cuda_launch_multiblock(int op, const T* input_blob, T* output_blob,
                                            float* partials, int reduce_size, int partial_count, float coeff)
{
    switch (op)
    {
    case ReductionCudaOp_SUM:
        return reduction_cuda_launch_multiblock<ReductionCudaOp_SUM>(
            input_blob, output_blob, partials, reduce_size, partial_count, coeff);
    case ReductionCudaOp_ASUM:
        return reduction_cuda_launch_multiblock<ReductionCudaOp_ASUM>(
            input_blob, output_blob, partials, reduce_size, partial_count, coeff);
    case ReductionCudaOp_SUMSQ:
        return reduction_cuda_launch_multiblock<ReductionCudaOp_SUMSQ>(
            input_blob, output_blob, partials, reduce_size, partial_count, coeff);
    case ReductionCudaOp_MEAN:
        return reduction_cuda_launch_multiblock<ReductionCudaOp_MEAN>(
            input_blob, output_blob, partials, reduce_size, partial_count, coeff);
    case ReductionCudaOp_MAX:
        return reduction_cuda_launch_multiblock<ReductionCudaOp_MAX>(
            input_blob, output_blob, partials, reduce_size, partial_count, coeff);
    case ReductionCudaOp_MIN:
        return reduction_cuda_launch_multiblock<ReductionCudaOp_MIN>(
            input_blob, output_blob, partials, reduce_size, partial_count, coeff);
    case ReductionCudaOp_PROD:
        return reduction_cuda_launch_multiblock<ReductionCudaOp_PROD>(
            input_blob, output_blob, partials, reduce_size, partial_count, coeff);
    case ReductionCudaOp_L1:
        return reduction_cuda_launch_multiblock<ReductionCudaOp_L1>(
            input_blob, output_blob, partials, reduce_size, partial_count, coeff);
    case ReductionCudaOp_L2:
        return reduction_cuda_launch_multiblock<ReductionCudaOp_L2>(
            input_blob, output_blob, partials, reduce_size, partial_count, coeff);
    case ReductionCudaOp_LogSum:
        return reduction_cuda_launch_multiblock<ReductionCudaOp_LogSum>(
            input_blob, output_blob, partials, reduce_size, partial_count, coeff);
    default:
        return -1;
    }
}

template<typename T>
static int reduction_cuda_dispatch(int op, const CudaMat& input, CudaMat& output, const ReductionCudaParam& p,
                                   bool contiguous, float* partials, int partial_count)
{
    const T* src = static_cast<const T*>(input.gpu_data);
    T* dst = static_cast<T*>(output.gpu_data);
    if (partials)
        return reduction_cuda_launch_multiblock(op, src, dst, partials, p.reduce_size, partial_count, p.coeff);
    return reduction_cuda_launch(op, src, dst, p, contiguous);
}

static bool reduction_cuda_reuse_output(const CudaMat& output_blob, int dims, int w, int h, int d, int c, size_t elemsize)
{
    return output_blob.dims == dims && output_blob.w == w && output_blob.h == h
           && output_blob.d == d && output_blob.c == c && output_blob.elemsize == elemsize;
}

static int reduction_cuda_prepare_output(CudaMat& output_blob, int dims, int w, int h, int d, int c, size_t elemsize, CudaAllocator* allocator)
{
    if (output_blob.allocator == allocator && reduction_cuda_reuse_output(output_blob, dims, w, h, d, c, elemsize))
        return 0;

    output_blob.release();

    if (dims == 1)
        output_blob.create(w, elemsize, allocator);
    else if (dims == 2)
        output_blob.create(w, h, elemsize, allocator);
    else if (dims == 3)
        output_blob.create(w, h, c, elemsize, allocator);
    else if (dims == 4)
        output_blob.create(w, h, d, c, elemsize, allocator);
    else
        return -1;

    return output_blob.empty() ? -100 : 0;
}

static void reduction_cuda_resolve_output_mapping(const CudaMat& input_blob, bool keepdims, bool reduce_w,
                                                  bool reduce_h, bool reduce_d, bool reduce_c, int outdims,
                                                  int& map_w, int& map_h, int& map_d, int& map_c)
{
    const int dims = input_blob.dims;

    if (keepdims)
    {
        map_w = 3;
        map_h = dims >= 2 ? 2 : -1;
        map_d = dims >= 4 ? 1 : -1;
        map_c = dims >= 3 ? 0 : -1;
        return;
    }

    map_w = -1;
    map_h = -1;
    map_d = -1;
    map_c = -1;

    int surviving[4];
    int surviving_count = 0;

    if (dims >= 3 && !reduce_c)
        surviving[surviving_count++] = 0;
    if (dims >= 4 && !reduce_d)
        surviving[surviving_count++] = 1;
    if (dims >= 2 && !reduce_h)
        surviving[surviving_count++] = 2;
    if (!reduce_w)
        surviving[surviving_count++] = 3;

    if (surviving_count >= 1)
        map_w = surviving[surviving_count - 1];
    if (surviving_count >= 2)
        map_h = surviving[surviving_count - 2];
    if (surviving_count >= 3)
    {
        if (outdims >= 4)
            map_d = surviving[surviving_count - 3];
        else
            map_c = surviving[surviving_count - 3];
    }
    if (surviving_count >= 4)
        map_c = surviving[surviving_count - 4];
}

int Reduction_cuda::reduction_cuda(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const
{
    if (input_blob.empty() || !input_blob.gpu_data || (input_blob.elemsize != 4u && !(input_blob.elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage))))
        return -1;
    if (input_blob.dims < 1 || input_blob.dims > 4)
        return -1;
    if (operation < ReductionCudaOp_SUM || operation > ReductionCudaOp_LogSumExp)
        return -1;
    const int* axis = axes;
    for (int i = 0; !reduce_all && i < axes.w; i++)
        if (axis[i] < -input_blob.dims || axis[i] >= input_blob.dims)
            return -1;

    Mat bottom_shape;
    bottom_shape.dims = input_blob.dims;
    bottom_shape.w = input_blob.w;
    bottom_shape.h = input_blob.h;
    bottom_shape.d = input_blob.d;
    bottom_shape.c = input_blob.c;

    bool reduce_w, reduce_h, reduce_d, reduce_c;
    int outdims, outw, outh, outd, outc;
    resolve_reduce_flags_and_output_shape(bottom_shape, reduce_w, reduce_h, reduce_d, reduce_c,
                                          outdims, outw, outh, outd, outc);

    const int output_dims = outdims == 0 ? 1 : outdims;
    int ret = reduction_cuda_prepare_output(output_blob, output_dims, outw, outh, outd, outc, input_blob.elemsize, opt.blob_cudaallocator);
    if (ret != 0)
        return ret;

    ReductionCudaParam p;
    p.op = operation;
    p.dims = input_blob.dims;
    p.in_w = input_blob.w;
    p.in_h = input_blob.h;
    p.in_d = input_blob.d;
    p.in_c = input_blob.c;
    p.in_cstep = (int)input_blob.cstep;
    p.out_dims = output_blob.dims;
    p.out_w = output_blob.w;
    p.out_h = output_blob.h;
    p.out_d = output_blob.d;
    p.out_c = output_blob.c;
    p.out_cstep = (int)output_blob.cstep;
    p.out_total = output_blob.w * output_blob.h * output_blob.d * output_blob.c;
    p.reduce_w = reduce_w ? 1 : 0;
    p.reduce_h = reduce_h ? 1 : 0;
    p.reduce_d = reduce_d ? 1 : 0;
    p.reduce_c = reduce_c ? 1 : 0;
    p.reduce_size = 1;
    if (reduce_w)
        p.reduce_size *= input_blob.w;
    if (reduce_h)
        p.reduce_size *= input_blob.h;
    if (input_blob.dims == 4 && reduce_d)
        p.reduce_size *= input_blob.d;
    if (input_blob.dims >= 3 && reduce_c)
        p.reduce_size *= input_blob.c;

    reduction_cuda_resolve_output_mapping(input_blob, keepdims, reduce_w, reduce_h, reduce_d, reduce_c,
                                          outdims, p.map_w, p.map_h, p.map_d, p.map_c);

    float output_coeff = coeff;
    if (operation == ReductionOp_MEAN)
    {
        int scale = 1;
        if (input_blob.dims == 1)
        {
            scale = input_blob.w;
        }
        else
        {
            if (reduce_w)
                scale *= input_blob.w;
            if (reduce_h)
                scale *= input_blob.h;
            if (input_blob.dims == 4 && reduce_d)
                scale *= input_blob.d;
            if (input_blob.dims >= 3 && reduce_c)
                scale *= input_blob.c;
        }
        output_coeff = coeff / scale;
    }
    p.coeff = output_coeff;

    const bool reduce_channel = input_blob.dims >= 3 && reduce_c;
    const bool reduce_depth = input_blob.dims == 4 && reduce_d;
    const bool contiguous = !reduce_channel && reduce_w
                            && (!reduce_h || reduce_w)
                            && (!reduce_depth || (reduce_h && reduce_w));

    p.element_stride = 0;
    p.block_stride = 0;
    if (!contiguous)
        reduction_cuda_prepare_strides(p);

    CudaMat partials;
    int partial_count = 0;
    if (contiguous && p.out_total == 1 && p.reduce_size >= 65536 && operation != ReductionOp_LogSumExp)
    {
        // Per-call scratch on the launch stream permits overlapping callers. Devices
        // without stream-ordered allocation use the single-block path below.
        CudaAllocator* allocator = opt.workspace_cudaallocator;
        if (!allocator)
        {
            int device;
            if (cudaGetDevice(&device) != cudaSuccess)
                return -1;
            allocator = CudaAllocator::get_device_pool(device);
        }
        if (allocator)
        {
            partial_count = std::min((p.reduce_size - 1) / 4096 + 1, 256);
            partials.create(partial_count, sizeof(float), allocator);
            if (partials.empty())
                return -100;
        }
    }
    float* partials_ptr = static_cast<float*>(partials.gpu_data);

    if (input_blob.elemsize == sizeof(float))
        return reduction_cuda_dispatch<float>(operation, input_blob, output_blob, p, contiguous, partials_ptr, partial_count);
    if (opt.use_bf16_storage)
        return reduction_cuda_dispatch<ReductionStorage16<true> >(operation, input_blob, output_blob, p, contiguous, partials_ptr, partial_count);
    return reduction_cuda_dispatch<ReductionStorage16<false> >(operation, input_blob, output_blob, p, contiguous, partials_ptr, partial_count);
}

} // namespace ncnn
#endif // NCNN_CUDA
