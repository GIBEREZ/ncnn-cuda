// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "spectrogram_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>

namespace ncnn {

    struct SpectrogramBF16
    {
        unsigned short bits;

        __device__ operator float() const
        {
            return __uint_as_float((unsigned int)bits << 16);
        }

        __device__ void operator=(float v)
        {
            bits = (unsigned short)((__float_as_uint(v) + 0x8000u) >> 16);
        }
    };

    struct SpectrogramPlan
    {
        int samples;
        int n_fft;
        int frames;
        int hop;
        int pad;
        int pad_type;
        int power;
        bool mirror;
        size_t stride;
        float norm;
        const float* window;
        const float2* roots;
    };

    template<typename T>
    static __device__ __forceinline__ float spectrogram_sample(const T* input, const SpectrogramPlan& p, int start, int k)
    {
        int x = start + k;
        if ((unsigned int)x >= (unsigned int)p.samples)
        {
            if (p.pad_type == 0)
                return 0.f;
            if (p.pad_type == 1)
                x = x < 0 ? 0 : p.samples - 1;
            else
                x = x < 0 ? -x : p.samples - 2 - (x - p.samples);
        }
        return (float)input[x] * p.window[k];
    }

    template<typename T>
    static __device__ __forceinline__ void spectrogram_store(T* output, const SpectrogramPlan& p, int frame, int bin, float2 v)
    {
        const float re = v.x * p.norm;
        const float im = v.y * p.norm;
        const bool mirror = p.mirror && bin > 0 && bin < p.n_fft - bin;
        if (p.power == 0)
        {
            T* dst = output + bin * p.stride + 2 * frame;
            dst[0] = re;
            dst[1] = im;
            if (mirror)
            {
                T* other = output + (p.n_fft - bin) * p.stride + 2 * frame;
                other[0] = re;
                other[1] = -im;
            }
        }
        else
        {
            const float energy = re * re + im * im;
            const float result = p.power == 1 ? sqrtf(energy) : energy;
            output[bin * p.stride + frame] = result;
            if (mirror)
                output[(p.n_fft - bin) * p.stride + frame] = result;
        }
    }

    // Decimation in frequency keeps signal reads contiguous. The first
    // butterfly handles real inputs and fuses border extension and windowing.
    template<typename T>
    static __global__ void spectrogram_kernel(const T* input, T* output, SpectrogramPlan p)
    {
        extern __shared__ float2 spectrum[];
        const int frame = blockIdx.x;
        const int start = frame * p.hop - p.pad;
        const int pairs = p.n_fft / 2;
        for (int i = threadIdx.x; i < pairs; i += blockDim.x)
        {
            const float a = spectrogram_sample(input, p, start, i);
            const float b = spectrogram_sample(input, p, start, i + pairs);
            const float2 w = p.roots[i];
            spectrum[i] = make_float2(a + b, 0.f);
            spectrum[i + pairs] = make_float2((a - b) * w.x, (a - b) * w.y);
        }
        __syncthreads();

        int shift = 1;
        for (int span = pairs / 2; span; span >>= 1, shift++)
        {
            for (int i = threadIdx.x; i < pairs; i += blockDim.x)
            {
                const int offset = i & (span - 1);
                const int left = 2 * i - offset;
                const float2 a = spectrum[left];
                const float2 b = spectrum[left + span];
                const float2 w = p.roots[offset << shift];
                const float x = a.x - b.x;
                const float y = a.y - b.y;
                spectrum[left] = make_float2(a.x + b.x, a.y + b.y);
                spectrum[left + span] = make_float2(x * w.x - y * w.y, x * w.y + y * w.x);
            }
            __syncthreads();
        }

        // The result is bit-reversed. Real inputs need only bins 0..N/2.
        for (int bin = threadIdx.x; bin <= pairs; bin += blockDim.x)
            spectrogram_store(output, p, frame, bin, spectrum[__brev(bin) >> (32 - shift)]);
    }

    // Arbitrary lengths, including odd N and frames too large for shared FFT.
    // Wrap the phase index instead of evaluating trigonometry per sample.
    template<typename T>
    static __global__ void spectrogram_dft_kernel(const T* input, T* output, SpectrogramPlan p)
    {
        const int frame = blockIdx.x % p.frames;
        const int bin = blockIdx.x / p.frames * blockDim.x + threadIdx.x;
        if (bin > p.n_fft / 2)
            return;

        const int start = frame * p.hop - p.pad;
        float2 sum = make_float2(0.f, 0.f);
        unsigned int phase = 0;
        for (int k = 0; k < p.n_fft; k++)
        {
            const float v = spectrogram_sample(input, p, start, k);
            const float2 w = p.roots[phase];
            sum.x = fmaf(v, w.x, sum.x);
            sum.y = fmaf(v, w.y, sum.y);
            phase += bin;
            if (phase >= (unsigned int)p.n_fft)
                phase -= p.n_fft;
        }
        spectrogram_store(output, p, frame, bin, sum);
    }

    template<typename T>
    static void spectrogram_launch(const CudaMat& input_blob, CudaMat& output_blob, const SpectrogramPlan& p, bool radix2, cudaStream_t stream)
    {
        const T* input = static_cast<const T*>(input_blob.gpu_data);
        T* output = static_cast<T*>(output_blob.gpu_data);
        const int count = p.n_fft / 2 + (radix2 ? 0 : 1);
        const int threads_per_block = count >= 256 ? 256 : (count + 31) / 32 * 32;
        if (radix2)
        {
            const int blocks_per_grid = p.frames;
            spectrogram_kernel<<<blocks_per_grid, threads_per_block, p.n_fft * sizeof(float2), stream>>>(input, output, p);
        }
        else
        {
            const int blocks_per_grid = p.frames * ((count + threads_per_block - 1) / threads_per_block);
            spectrogram_dft_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, p);
        }
    }

    int spectrogram_cuda(const CudaMat& input_blob, CudaMat& output_blob, const Spectrogram& params,
                         const CudaMat& window, const CudaMat& roots, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Spectrogram forward failed  get_stream returned %d", ret);
            return ret;
        }

        SpectrogramPlan p;
        p.samples = input_blob.w;
        p.n_fft = params.n_fft;
        p.frames = params.power == 0 ? output_blob.h : output_blob.w;
        p.hop = params.hoplen;
        p.pad = params.center == 1 ? p.n_fft / 2 : 0;
        p.pad_type = params.pad_type;
        p.power = params.power;
        p.mirror = !params.onesided;
        p.stride = p.power == 0 ? output_blob.cstep : (size_t)p.frames;
        p.norm = params.normalized == 1 ? 1.f / sqrtf((float)p.n_fft) : params.normalized == 2 ? params.window_data[p.n_fft] : 1.f;
        p.window = static_cast<const float*>(window.gpu_data);
        p.roots = static_cast<const float2*>(roots.gpu_data);
        const bool radix2 = roots.h == p.n_fft / 2;

        if (input_blob.elemsize == 4u)
            spectrogram_launch<float>(input_blob, output_blob, p, radix2, stream);
        else if (opt.use_bf16_storage)
            spectrogram_launch<SpectrogramBF16>(input_blob, output_blob, p, radix2, stream);
        else
            spectrogram_launch<__half>(input_blob, output_blob, p, radix2, stream);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Spectrogram forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
