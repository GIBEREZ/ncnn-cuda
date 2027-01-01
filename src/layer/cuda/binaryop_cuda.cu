// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "binaryop_cuda.h"

#if NCNN_CUDA

#include <climits>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdint.h>
#include <type_traits>

namespace ncnn {

    struct BinaryOpShape
    {
        int w;
        int h;
        int d;
        int c;
        int cstep;
    };

    static BinaryOpShape binaryop_shape(const CudaMat& m)
    {
        return {m.w, m.h, m.d, m.c, (int)m.cstep};
    }

    static bool binaryop_same_layout(const CudaMat& a, const CudaMat& b)
    {
        return a.w == b.w && a.h == b.h && a.d == b.d && a.c == b.c && a.cstep == b.cstep;
    }

    static __device__ __forceinline__ int binaryop_index(int x, int y, int z, int q, const BinaryOpShape& s)
    {
        return min(q, s.c - 1) * s.cstep + (min(z, s.d - 1) * s.h + min(y, s.h - 1)) * s.w + min(x, s.w - 1);
    }

    static __device__ __forceinline__ float binaryop_floor_mod(float a, float b)
    {
        float r = fmodf(a, b);
        if (r != 0.f && (r < 0.f) != (b < 0.f))
            r += b;
        return r;
    }

    static __device__ __forceinline__ float binaryop_math(float x, float y, int op_type)
    {
        switch (op_type)
        {
        case BinaryOp::Operation_ADD: return x + y;
        case BinaryOp::Operation_SUB: return x - y;
        case BinaryOp::Operation_MUL: return x * y;
        case BinaryOp::Operation_DIV: return x / y;
        case BinaryOp::Operation_MAX: return x < y ? y : x;
        case BinaryOp::Operation_MIN: return y < x ? y : x;
        case BinaryOp::Operation_POW: return powf(x, y);
        case BinaryOp::Operation_RSUB: return y - x;
        case BinaryOp::Operation_RDIV: return y / x;
        case BinaryOp::Operation_RPOW: return powf(y, x);
        case BinaryOp::Operation_ATAN2: return atan2f(x, y);
        case BinaryOp::Operation_RATAN2: return atan2f(y, x);
        case BinaryOp::Operation_FMOD: return fmodf(x, y);
        case BinaryOp::Operation_RFMOD: return fmodf(y, x);
        case BinaryOp::Operation_LOGADDEXP:
        {
            const float maximum = x < y ? y : x;
            const float minimum = y < x ? y : x;
            return maximum + log1pf(expf(minimum - maximum));
        }
        case BinaryOp::Operation_FLOOR_DIVIDE: return floorf(x / y);
        case BinaryOp::Operation_RFLOOR_DIVIDE: return floorf(y / x);
        case BinaryOp::Operation_REMAINDER: return binaryop_floor_mod(x, y);
        case BinaryOp::Operation_RREMAINDER: return binaryop_floor_mod(y, x);
        default: return __int_as_float(0x7fc00000);
        }
    }

    template<bool bf16, typename T>
    static __device__ __forceinline__ float binaryop_load(T bits)
    {
        if constexpr (std::is_same<T, float>::value)
            return bits;
        else if constexpr (bf16)
            return __uint_as_float((unsigned int)bits << 16);
        else
            return __half2float(__ushort_as_half(bits));
    }

    // Keep expensive math out of the common pointwise ADD/MUL/DIV kernels.
    template<bool bf16, bool half_math, bool basic, typename T>
    static __device__ __forceinline__ T binaryop_apply(T bits, float y, int op_type)
    {
        if constexpr (half_math)
        {
            const __half a = __ushort_as_half(bits);
            const __half b = __float2half_rn(y);
            if (op_type == BinaryOp::Operation_ADD)
                return __half_as_ushort(__hadd(a, b));
            if (op_type == BinaryOp::Operation_MUL)
                return __half_as_ushort(__hmul(a, b));
            if (op_type == BinaryOp::Operation_DIV)
                return __half_as_ushort(__hdiv(a, b));
            if (op_type == BinaryOp::Operation_SUB)
                return __half_as_ushort(__hsub(a, b));
            if (op_type == BinaryOp::Operation_RSUB)
                return __half_as_ushort(__hsub(b, a));
            if (op_type == BinaryOp::Operation_RDIV)
                return __half_as_ushort(__hdiv(b, a));
        }

        const float x = binaryop_load<bf16>(bits);
        float result;
        if constexpr (basic)
            result = op_type == BinaryOp::Operation_ADD ? x + y : op_type == BinaryOp::Operation_MUL ? x * y : x / y;
        else
            result = binaryop_math(x, y, op_type);

        if constexpr (std::is_same<T, float>::value)
            return result;
        else if constexpr (bf16)
        {
            const unsigned int value = __float_as_uint(result);
            // Rounding CUDA's 0x7fffffff NaN as a finite value produces -0.
            if ((value & 0x7fffffffu) > 0x7f800000u)
                return (unsigned short)((value >> 16) | 0x0040u);
            return (unsigned short)((value + 0x8000u) >> 16);
        }
        else
            return __half_as_ushort(__float2half_rn(result));
    }

    template<bool bf16, bool half_math, typename Vec>
    static __global__ void binaryop_vector_kernel(const Vec* a, const Vec* b, Vec* out, float scalar, int op_type, int count)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const Vec x = a[i];
        const Vec y = b ? b[i] : Vec{};
        Vec result;
        result.x = binaryop_apply<bf16, half_math, true>(x.x, b ? binaryop_load<bf16>(y.x) : scalar, op_type);
        result.y = binaryop_apply<bf16, half_math, true>(x.y, b ? binaryop_load<bf16>(y.y) : scalar, op_type);
        result.z = binaryop_apply<bf16, half_math, true>(x.z, b ? binaryop_load<bf16>(y.z) : scalar, op_type);
        result.w = binaryop_apply<bf16, half_math, true>(x.w, b ? binaryop_load<bf16>(y.w) : scalar, op_type);
        out[i] = result;
    }

    template<typename T, int lanes>
    struct alignas(sizeof(T) * lanes) BinaryOpPack
    {
        T v[lanes];
    };

    using BinaryOpPack8 = BinaryOpPack<unsigned short, 8>;

    // Each tile of the full input shares either one scalar or one vector.
    // Flatten h and d only when the smaller operand repeats over both axes
    // or matches both. Keep channel strides independent for expanded views.
    static int binaryop_broadcast_width(const CudaMat& b, const BinaryOpShape& os)
    {
        if (os.c > 65535 || (b.c != 1 && b.c != os.c))
            return 0;

        const bool same_rows = b.h == os.h && b.d == os.d;
        const bool one_row = b.h == 1 && b.d == 1;
        if (b.w == 1)
        {
            if (one_row)
                return os.w * os.h * os.d;
            return same_rows && os.h * os.d <= 65535 ? os.w : 0;
        }
        if (b.w != os.w)
            return 0;
        if (same_rows && b.c == 1 && os.c > 1)
            return os.w * os.h * os.d;
        return one_row && os.h * os.d <= 65535 ? os.w : 0;
    }

    template<bool bf16, bool half_math, int lanes, typename T>
    static __global__ void binaryop_broadcast_kernel(const T* a, const T* b, T* out, int op_type,
                                                     int width, int cstep, int bstep, bool row_scalar)
    {
        const int x = (blockIdx.x * blockDim.x + threadIdx.x) * lanes;
        if (x >= width)
            return;

        const int i = blockIdx.z * cstep + blockIdx.y * width + x;
        const T* rhs = b + blockIdx.z * bstep;
        using Pack = BinaryOpPack<T, lanes>;
        Pack value = *reinterpret_cast<const Pack*>(a + i);
        Pack other;
        if (row_scalar)
        {
            const T v = rhs[blockIdx.y];
            #pragma unroll
            for (int k = 0; k < lanes; ++k)
                other.v[k] = v;
        }
        else
            other = *reinterpret_cast<const Pack*>(rhs + x);

        #pragma unroll
        for (int k = 0; k < lanes; ++k)
            value.v[k] = binaryop_apply<bf16, half_math, true>(value.v[k], binaryop_load<bf16>(other.v[k]), op_type);
        *reinterpret_cast<Pack*>(out + i) = value;
    }

    template<bool bf16, int op_type>
    static __global__ void binaryop_vector8_kernel(const BinaryOpPack8* a, const BinaryOpPack8* b, BinaryOpPack8* out, int count)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const BinaryOpPack8 x = a[i];
        const BinaryOpPack8 y = b[i];
        BinaryOpPack8 result;
        #pragma unroll
        for (int k = 0; k < 8; k++)
            result.v[k] = binaryop_apply<bf16, false, true>(x.v[k], binaryop_load<bf16>(y.v[k]), op_type);
        out[i] = result;
    }

    template<bool bf16, bool half_math, bool basic, typename T>
    static __global__ void binaryop_kernel(const T* a, const T* b, T* out, float scalar, int op_type,
                                          BinaryOpShape as, BinaryOpShape bs, BinaryOpShape os, bool dense, int count)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        int ai = i;
        int bi = i;
        int oi = i;
        if (!dense)
        {
            const int x = i % os.w;
            const int row = i / os.w;
            const int y = row % os.h;
            const int plane = row / os.h;
            const int z = plane % os.d;
            const int q = plane / os.d;
            ai = binaryop_index(x, y, z, q, as);
            if (b)
                bi = binaryop_index(x, y, z, q, bs);
            oi = q * os.cstep + (z * os.h + y) * os.w + x;
        }
        const float y = b ? binaryop_load<bf16>(b[bi]) : scalar;
        out[oi] = binaryop_apply<bf16, half_math, basic>(a[ai], y, op_type);
    }

    template<typename T, bool bf16, bool half_math>
    static int binaryop_launch(const CudaMat& a, const CudaMat* b, float scalar, CudaMat& output_blob, int op_type, cudaStream_t stream)
    {
        const T* ap = static_cast<const T*>(a.gpu_data);
        const T* bp = b ? static_cast<const T*>(b->gpu_data) : nullptr;
        T* out = static_cast<T*>(output_blob.gpu_data);

        const BinaryOpShape os = binaryop_shape(output_blob);
        const int plane = os.w * os.h * os.d;
        const int count = plane * os.c;
        const bool dense = (os.c == 1 || os.cstep == plane) && binaryop_same_layout(a, output_blob)
                           && (!b || binaryop_same_layout(*b, output_blob));
        const bool basic = op_type == BinaryOp::Operation_ADD || op_type == BinaryOp::Operation_MUL || op_type == BinaryOp::Operation_DIV;
        using Vec = typename std::conditional<std::is_same<T, float>::value, float4, ushort4>::type;
        // Matching, owned channels may include a short alignment gap. Keep
        // the last vector inside the logical extent even for a shortened view.
        const bool padded = !dense && a.refcount && output_blob.refcount && b && b->refcount
                            && os.cstep > plane && os.cstep - plane < 16 / (int)sizeof(T)
                            && binaryop_same_layout(a, output_blob) && binaryop_same_layout(*b, output_blob);
        const size_t extent = padded ? (size_t)(os.c - 1) * os.cstep + plane : count;

        // Only ADD and MUL can swap operands to put the full tensor first.
        const bool broadcast = basic && b && !dense && !padded;
        const bool reverse = broadcast && (op_type == BinaryOp::Operation_ADD || op_type == BinaryOp::Operation_MUL)
                             && binaryop_same_layout(*b, output_blob);
        const CudaMat* rhs = reverse ? &a : b;
        const int width = broadcast && (reverse || binaryop_same_layout(a, output_blob)) ? binaryop_broadcast_width(*rhs, os) : 0;
        if (basic && (dense || padded) && extent <= INT_MAX && extent % 4 == 0 && (((uintptr_t)ap | (uintptr_t)bp | (uintptr_t)out) % alignof(Vec)) == 0)
        {
            const int threads_per_block = 256;
            const int blocks_per_grid = ((int)extent / 4 - 1) / threads_per_block + 1;
            // Only use eight lanes for FP16 tensor addition and BF16 tensor multiplication.
            constexpr int wide_op = bf16 ? BinaryOp::Operation_MUL : BinaryOp::Operation_ADD;
            if (sizeof(T) == 2 && !half_math && bp && op_type == wide_op && extent % 8 == 0
                && (((uintptr_t)ap | (uintptr_t)bp | (uintptr_t)out) % alignof(BinaryOpPack8)) == 0)
            {
                binaryop_vector8_kernel<bf16, wide_op><<<blocks_per_grid, threads_per_block / 2, 0, stream>>>(
                    reinterpret_cast<const BinaryOpPack8*>(ap), reinterpret_cast<const BinaryOpPack8*>(bp),
                    reinterpret_cast<BinaryOpPack8*>(out), (int)extent / 8);
            }
            else
                binaryop_vector_kernel<bf16, half_math><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    reinterpret_cast<const Vec*>(ap), reinterpret_cast<const Vec*>(bp), reinterpret_cast<Vec*>(out), scalar, op_type, (int)extent / 4);
        }
        else if (width >= 64)
        {
            const T* x = reverse ? bp : ap;
            const T* y = reverse ? ap : bp;
            const bool row_scalar = rhs->w == 1;
            const int bstep = rhs->c == 1 ? 0 : (int)rhs->cstep;
            const bool vectorize = width % 4 == 0 && (os.c == 1 || os.cstep % 4 == 0)
                                   && ((uintptr_t)x | (uintptr_t)out) % alignof(Vec) == 0
                                   && (row_scalar || (bstep % 4 == 0 && (uintptr_t)y % alignof(Vec) == 0));
            const int cols = vectorize ? width / 4 : width;
            const int threads_per_block = cols <= 32 ? 32 : cols <= 64 ? 64 : 128;
            const dim3 blocks_per_grid((cols - 1) / threads_per_block + 1, plane / width, os.c);
            if (vectorize)
                binaryop_broadcast_kernel<bf16, half_math, 4><<<blocks_per_grid, threads_per_block, 0, stream>>>(x, y, out, op_type, width, os.cstep, bstep, row_scalar);
            else
                binaryop_broadcast_kernel<bf16, half_math, 1><<<blocks_per_grid, threads_per_block, 0, stream>>>(x, y, out, op_type, width, os.cstep, bstep, row_scalar);
        }
        else
        {
            const BinaryOpShape as = binaryop_shape(a);
            const BinaryOpShape bs = b ? binaryop_shape(*b) : BinaryOpShape{};
            const int threads_per_block = 256;
            const int blocks_per_grid = (count - 1) / threads_per_block + 1;
            if (basic)
                binaryop_kernel<bf16, half_math, true><<<blocks_per_grid, threads_per_block, 0, stream>>>(ap, bp, out, scalar, op_type, as, bs, os, dense, count);
            else
                binaryop_kernel<bf16, half_math, false><<<blocks_per_grid, threads_per_block, 0, stream>>>(ap, bp, out, scalar, op_type, as, bs, os, dense, count);
        }

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA BinaryOp %s failed  kernel launch failed  %s", ap == out ? "inplace" : "forward", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    static int binaryop_dispatch(const CudaMat& a, const CudaMat* b, float scalar, CudaMat& output_blob, int op_type, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA BinaryOp %s failed  get_stream returned %d", a.gpu_data == output_blob.gpu_data ? "inplace" : "forward", ret);
            return ret;
        }

        if (a.elemsize == 4u)
            return binaryop_launch<float, false, false>(a, b, scalar, output_blob, op_type, stream);
        if (opt.use_bf16_storage)
            return binaryop_launch<unsigned short, true, false>(a, b, scalar, output_blob, op_type, stream);
        if (opt.use_fp16_arithmetic)
            return binaryop_launch<unsigned short, false, true>(a, b, scalar, output_blob, op_type, stream);
        return binaryop_launch<unsigned short, false, false>(a, b, scalar, output_blob, op_type, stream);
    }

    int binaryop_cuda(const CudaMat& a, const CudaMat& b, CudaMat& output_blob, int op_type, CudaCompute& cmd, const Option& opt)
    {
        return binaryop_dispatch(a, &b, 0.f, output_blob, op_type, cmd, opt);
    }

    int binaryop_cuda(const CudaMat& input_blob, float b, CudaMat& output_blob, int op_type, CudaCompute& cmd, const Option& opt)
    {
        return binaryop_dispatch(input_blob, nullptr, b, output_blob, op_type, cmd, opt);
    }

    int binaryop_cuda_inplace(CudaMat& input_blob, float b, int op_type, CudaCompute& cmd, const Option& opt)
    {
        return binaryop_dispatch(input_blob, nullptr, b, input_blob, op_type, cmd, opt);
    }

} // namespace ncnn

#endif // NCNN_CUDA
