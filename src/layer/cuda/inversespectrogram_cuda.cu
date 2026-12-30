// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "inversespectrogram_cuda.h"

#if NCNN_CUDA
#include <cuda_fp16.h>
#include <math.h>
#include <limits.h>

namespace ncnn {

    struct InverseSpectrogramBF16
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

    struct InverseSpectrogramPlan
    {
        int n, frames, bins, cstep, hop, offset, length, returns;
        float scale;
        const float* window;
        const float2* roots;
        bool matrix;
    };

    template<typename T>
    struct alignas(2 * sizeof(T)) InverseSpectrogramBin
    {
        T re, im;
    };

    template<typename T>
    static __device__ float2 read_bin(const T* input, const InverseSpectrogramPlan& p, int frame, int k)
    {
        const bool mirror = k >= p.bins;
        const int bin = mirror ? p.n - k : k;
        const T* src = input + bin * p.cstep + 2 * frame;
        const InverseSpectrogramBin<T> pair = *reinterpret_cast<const InverseSpectrogramBin<T>*>(src);
        return make_float2((float)pair.re * p.scale, (float)pair.im * (mirror ? -p.scale : p.scale));
    }

    static __device__ __forceinline__ float2 complex_product(float2 a, float2 b)
    {
        return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
    }

    // One block per frame. Bit-reversed input gives natural order on output.
    // A single shared buffer fits even a 4096-point complex transform.
    template<typename T>
    static __global__ void inversespectrogram_radix2_kernel(const T* input, float2* frames, InverseSpectrogramPlan p)
    {
        extern __shared__ float2 signal[];
        const int frame = blockIdx.x;
        const int shift = __clz(p.n) + 1;
        for (int k = threadIdx.x; k < p.n; k += blockDim.x)
            signal[__brev(k) >> shift] = read_bin(input, p, frame, k);
        __syncthreads();
        for (int width = 1, step = p.n / 2; width < p.n; width *= 2, step >>= 1)
        {
            for (int t = threadIdx.x; t < p.n / 2; t += blockDim.x)
            {
                const int offset = t & (width - 1);
                const int i = 2 * t - offset;
                const float2 a = signal[i];
                const float2 b = complex_product(signal[i + width], p.roots[offset * step]);
                signal[i] = make_float2(a.x + b.x, a.y + b.y);
                signal[i + width] = make_float2(a.x - b.x, a.y - b.y);
            }
            __syncthreads();
        }
        for (int i = threadIdx.x; i < p.n; i += blockDim.x)
            frames[frame * p.n + i] = signal[i];
    }

    // Stockham stages alternate two shared buffers. A natural-order sweep
    // groups Radix sub-transforms without an explicit digit permutation.
    template<int Radix>
    static __device__ void inverse_stage(const float2* src, float2* dst, int width, const InverseSpectrogramPlan& p)
    {
        const int groups = p.n / Radix;
        const int step = groups / width;
        for (int t = threadIdx.x; t < groups; t += blockDim.x)
        {
            const int j = t % width;
            const int base = (t - j) * Radix + j;
            float2 values[Radix];
            values[0] = src[t];
            #pragma unroll
            for (int k = 1; k < Radix; ++k)
                values[k] = complex_product(src[t + k * groups], p.roots[k * j * step]);
            #pragma unroll
            for (int u = 0; u < Radix; ++u)
            {
                float2 sum = values[0];
                #pragma unroll
                for (int k = 1; k < Radix; ++k)
                {
                    const float2 term = u == 0 ? values[k] : complex_product(values[k], p.roots[(u * k % Radix) * groups]);
                    sum.x += term.x;
                    sum.y += term.y;
                }
                dst[base + u * width] = sum;
            }
        }
    }

    template<typename T>
    static __global__ void inversespectrogram_mixed_kernel(const T* input, float2* frames, InverseSpectrogramPlan p)
    {
        extern __shared__ float2 signal[];
        float2* src = signal;
        float2* dst = signal + p.n;
        const int frame = blockIdx.x;
        for (int k = threadIdx.x; k < p.n; k += blockDim.x)
            src[k] = read_bin(input, p, frame, k);
        __syncthreads();
        for (int width = 1; width < p.n;)
        {
            const int remaining = p.n / width;
            if (remaining % 2 == 0)
            {
                inverse_stage<2>(src, dst, width, p);
                width *= 2;
            }
            else if (remaining % 3 == 0)
            {
                inverse_stage<3>(src, dst, width, p);
                width *= 3;
            }
            else
            {
                inverse_stage<5>(src, dst, width, p);
                width *= 5;
            }
            __syncthreads();
            float2* tmp = src;
            src = dst;
            dst = tmp;
        }
        for (int i = threadIdx.x; i < p.n; i += blockDim.x)
            frames[frame * p.n + i] = src[i];
    }

    template<bool Matrix, typename T>
    static __device__ float2 inverse_sample(const T* input, const InverseSpectrogramPlan& p, int frame, int i, bool use_table)
    {
        int angle = 0;
        float2 sum = make_float2(0.f, 0.f);
        // For short phase matrices a warp covers all bins in one or two
        // steps. Large direct transforms retain serial reference order.
        for (int k = Matrix ? threadIdx.x % 32 : 0; k < p.n; k += Matrix ? 32 : 1)
        {
            const float2 bin = read_bin(input, p, frame, k);
            float sine, cosine;
            if (Matrix)
            {
                const float2 w = p.roots[i * p.n + k];
                cosine = w.x;
                sine = w.y;
            }
            else if (use_table)
            {
                const float2 w = p.roots[angle];
                cosine = w.x;
                sine = w.y;
                angle += i;
                if (angle >= p.n)
                    angle -= p.n;
            }
            else
            {
                sincosf((float)(6.28318530717958647692 * i * k / p.n), &sine, &cosine);
            }
            sum.x += bin.x * cosine - bin.y * sine;
            sum.y += bin.x * sine + bin.y * cosine;
        }
        return sum;
    }

    // Each sample gathers overlapping frames in order, with no atomics or
    // separately materialized window-sum buffer. Uncovered samples stay zero.
    template<typename T, bool Transformed, bool Matrix>
    static __device__ __forceinline__ void overlap_add(const T* input, T* output, const float2* frames, InverseSpectrogramPlan p)
    {
        const int sample = Matrix ? blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32
                                  : blockIdx.x * blockDim.x + threadIdx.x;
        if (sample >= p.length)
            return;
        const int position = sample + p.offset;
        const int first = position < p.n ? 0 : (position - p.n) / p.hop + 1;
        const int last = min(position / p.hop, p.frames - 1);
        float2 sum = make_float2(0.f, 0.f);
        float energy = 0.f;
        for (int frame = first; frame <= last; ++frame)
        {
            const int i = position - frame * p.hop;
            const float w = p.window[i];
            if (w == 0.f)
                continue;
            const float2 value = Transformed ? frames[frame * p.n + i] : inverse_sample<Matrix>(input, p, frame, i, p.roots != nullptr);
            sum.x += value.x / p.n * w;
            sum.y += value.y / p.n * w;
            energy += w * w;
        }
        if (Matrix)
        {
            #pragma unroll
            for (int delta = 16; delta; delta >>= 1)
            {
                sum.x += __shfl_down_sync(0xffffffffu, sum.x, delta);
                sum.y += __shfl_down_sync(0xffffffffu, sum.y, delta);
            }
            if (threadIdx.x % 32)
                return;
        }
        // Near a window zero the normalization amplifies phase rounding.
        // Match the reference's unreduced float angle for those weak samples.
        if (!Matrix && p.roots && energy > 0.f && energy < 0.01f)
        {
            sum = make_float2(0.f, 0.f);
            for (int frame = first; frame <= last; ++frame)
            {
                const int i = position - frame * p.hop;
                const float w = p.window[i];
                if (w == 0.f)
                    continue;
                const float2 value = inverse_sample<false>(input, p, frame, i, false);
                sum.x += value.x / p.n * w;
                sum.y += value.y / p.n * w;
            }
        }
        if (energy != 0.f)
        {
            sum.x /= energy;
            sum.y /= energy;
        }
        if (p.returns == 0)
        {
            output[2 * sample] = sum.x;
            output[2 * sample + 1] = sum.y;
        }
        else
        {
            output[sample] = p.returns == 1 ? sum.x : sum.y;
        }
    }

    template<typename T>
    static __global__ void inversespectrogram_table_kernel(const T* input, T* output, InverseSpectrogramPlan p)
    {
        overlap_add<T, false, true>(input, output, nullptr, p);
    }

    template<typename T, bool Transformed>
    static __global__ void inversespectrogram_kernel(const T* input, T* output, const float2* frames, InverseSpectrogramPlan p)
    {
        overlap_add<T, Transformed, false>(input, output, frames, p);
    }

    static int check_inverse_launch()
    {
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA InverseSpectrogram forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    template<typename T>
    static int launch_inverse(const CudaMat& input_blob, CudaMat& output_blob, InverseSpectrogramPlan p,
                              cudaStream_t stream, CudaAllocator* allocator)
    {
        const T* input = static_cast<const T*>(input_blob.gpu_data);
        T* output = static_cast<T*>(output_blob.gpu_data);
        const bool radix2 = (p.n & (p.n - 1)) == 0;
        int remainder = p.n;
        for (int factor = 2; factor <= 5; ++factor)
            while (remainder % factor == 0)
                remainder /= factor;

        // Use at most 48 KiB of shared memory per block. For short transforms,
        // irregular prime factors and huge frame batches, gather directly.
        const bool fft = p.roots && p.n >= 32 && p.frames <= INT_MAX / p.n
                         && (radix2 || (remainder == 1 && p.n <= 3072));
        CudaMat transformed;
        if (fft)
        {
            transformed.create(p.frames * p.n, sizeof(float2), allocator);
            if (transformed.empty() || !transformed.gpu_data)
            {
                NCNN_LOGE("  *  CUDA InverseSpectrogram forward failed  frame workspace allocation failed");
                return -100;
            }
            float2* frames = static_cast<float2*>(transformed.gpu_data);
            const int threads_per_block = p.n <= 64 ? 32 : p.n <= 128 ? 64 : p.n <= 256 ? 128 : 256;
            const int blocks_per_grid = p.frames;
            const size_t bytes = p.n * sizeof(float2);
            if (radix2)
                inversespectrogram_radix2_kernel<<<blocks_per_grid, threads_per_block, bytes, stream>>>(input, frames, p);
            else
                inversespectrogram_mixed_kernel<<<blocks_per_grid, threads_per_block, 2 * bytes, stream>>>(input, frames, p);
            if (check_inverse_launch() != 0)
                return -1;
        }

        const int threads_per_block = 128;
        const int samples_per_block = p.matrix ? threads_per_block / 32 : threads_per_block;
        const int blocks_per_grid = (p.length - 1) / samples_per_block + 1;
        if (p.matrix)
            inversespectrogram_table_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, p);
        else if (fft)
            inversespectrogram_kernel<T, true><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                input, output, static_cast<const float2*>(transformed.gpu_data), p);
        else
            inversespectrogram_kernel<T, false><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, nullptr, p);
        return check_inverse_launch();
    }

    int inversespectrogram_cuda(const CudaMat& input_blob, CudaMat& output_blob,
                                const InverseSpectrogram& params, const CudaMat& window, const CudaMat& roots,
                                CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA InverseSpectrogram forward failed  get_stream returned %d", ret);
            return ret;
        }
        const float scale = params.normalized == 2 ? params.window_data[params.n_fft]
                            : params.normalized == 1 ? (float)sqrt((double)params.n_fft) : 1.f;
        const InverseSpectrogramPlan plan = {params.n_fft, input_blob.h, input_blob.c, (int)input_blob.cstep, params.hoplen,
                                             params.center == 1 ? params.n_fft / 2 : 0,
                                             params.returns == 0 ? output_blob.h : output_blob.w, params.returns,
                                             scale, static_cast<const float*>(window.gpu_data),
                                             static_cast<const float2*>(roots.gpu_data), roots.h > params.n_fft};
        CudaAllocator* allocator = opt.workspace_cudaallocator ? opt.workspace_cudaallocator : cmd.blob_allocator();
        if (input_blob.elemsize == 4u)
            return launch_inverse<float>(input_blob, output_blob, plan, stream, allocator);
        if (opt.use_bf16_storage)
            return launch_inverse<InverseSpectrogramBF16>(input_blob, output_blob, plan, stream, allocator);
        return launch_inverse<__half>(input_blob, output_blob, plan, stream, allocator);
    }

} // namespace ncnn
#endif // NCNN_CUDA
