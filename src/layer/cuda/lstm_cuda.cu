// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "lstm_cuda.h"

#if NCNN_CUDA
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <limits.h>

namespace ncnn {
    namespace {

    template<bool bf16>
    struct Storage16
    {
        unsigned short bits;

        __device__ operator float() const
        {
            return bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
        }

        __device__ void operator=(float value)
        {
            bits = bf16 ? (unsigned short)((__float_as_uint(value) + 0x8000u) >> 16) : __half_as_ushort(__float2half_rn(value));
        }
    };

    struct Sequence
    {
        const void* input;
        const void* initial_hidden;
        const void* initial_cell;
        void* output;
        void* final_hidden;
        void* final_cell;
        const void* projection;
        int hidden_size;
        const void* input_weights;
        const void* recurrent_weights;
        const float* bias;
#if NCNN_INT8
        const float* input_descales;
        const float* recurrent_descales;
#endif
        float* workspace;
        int stride;
        int width;
        int steps;
        int outputs;
        int direction;
        bool packed_dot;
    };

    // Eight lanes cooperate on short rows, a whole warp on longer ones.
    // The subwarp mask excludes inactive rows in the final partial warp.
    template<int lanes, typename T>
    __device__ __forceinline__ T reduce_sum(T value)
    {
        const unsigned int mask = lanes == 32 ? 0xffffffffu : 0xffu << (threadIdx.x & 24);
        #pragma unroll
        for (int offset = lanes / 2; offset; offset >>= 1)
            value += __shfl_down_sync(mask, value, offset, lanes);
        return value;
    }

    template<int lanes, typename T, typename U>
    __device__ __forceinline__ float dot(const T* values, const U* weights, int count)
    {
        float sum = 0.f;
        for (int i = threadIdx.x % lanes; i < count; i += lanes)
            sum += (float)values[i] * (float)weights[i];
        return reduce_sum<lanes>(sum);
    }

#if NCNN_INT8
    // Dynamic quantization uses one absmax per time row and one per previous state.
    __device__ __forceinline__ float quantize(const float* values, int count, signed char* quantized)
    {
        __shared__ float maxima[32];
        const int lane = threadIdx.x & 31;
        float peak = 0.f;
        for (int i = threadIdx.x; i < count; i += blockDim.x)
            peak = fmaxf(peak, fabsf(values[i]));
        for (int offset = 16; offset; offset >>= 1)
            peak = fmaxf(peak, __shfl_down_sync(0xffffffff, peak, offset));
        if (lane == 0)
            maxima[threadIdx.x >> 5] = peak;
        __syncthreads();

        peak = lane < (blockDim.x >> 5) ? maxima[lane] : 0.f;
        for (int offset = 16; offset; offset >>= 1)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, offset));
        const float scale = peak == 0.f ? 1.f : __fdiv_rn(127.f, peak);
        for (int i = threadIdx.x; i < count; i += blockDim.x)
            quantized[i] = (signed char)max(-127, min(127, (int)roundf(values[i] * scale)));
        __syncthreads();
        return __fdiv_rn(1.f, scale);
    }

    template<int lanes>
    __device__ __forceinline__ int integer_dot(const signed char* values, const signed char* weights, int count, bool packed)
    {
        int sum = 0;
#if __CUDA_ARCH__ >= 610
        // A multiple of four makes every row start naturally aligned.
        if (packed && count % 4 == 0)
        {
            for (int i = threadIdx.x % lanes; i < count / 4; i += lanes)
                sum = __dp4a(reinterpret_cast<const int*>(values)[i], reinterpret_cast<const int*>(weights)[i], sum);
            return reduce_sum<lanes>(sum);
        }
#endif
        for (int i = threadIdx.x % lanes; i < count; i += lanes)
            sum += (int)values[i] * (int)weights[i];
        return reduce_sum<lanes>(sum);
    }
#endif

    __device__ __forceinline__ float sigmoid(float x)
    {
        return 1.f / (1.f + expf(-x));
    }

    struct State
    {
        float* previous;
        float* next;
        float* cell;
        float* unprojected;
#if NCNN_INT8
        signed char* qx;
        signed char* qh;
        float* descales;
#endif

        __device__ State(const Sequence& s, float* memory, int step)
        {
            previous = memory + (step & 1) * s.outputs;
            next = memory + (1 - (step & 1)) * s.outputs;
            cell = memory + 2 * s.outputs;
            unprojected = cell + s.hidden_size;
#if NCNN_INT8
            if (s.input_descales)
            {
                descales = unprojected + (s.hidden_size == s.outputs ? 0 : s.hidden_size);
                qx = reinterpret_cast<signed char*>(descales + 2);
                qh = qx + ((s.width + 3u) & ~3u);
            }
#endif
        }

        template<typename T>
        __device__ void initialize(const Sequence& s)
        {
            const T* h0 = static_cast<const T*>(s.initial_hidden);
            for (int i = threadIdx.x; i < s.outputs; i += blockDim.x)
                previous[i] = h0 ? (float)h0[blockIdx.y * s.outputs + i] : 0.f;
            const T* c0 = static_cast<const T*>(s.initial_cell);
            for (int i = threadIdx.x; i < s.hidden_size; i += blockDim.x)
                cell[i] = c0 ? (float)c0[blockIdx.y * s.hidden_size + i] : 0.f;
        }
    };

    __device__ __forceinline__ int time_index(const Sequence& s, int t)
    {
        return s.direction == 1 || blockIdx.y == 1 ? s.steps - 1 - t : t;
    }

#if NCNN_INT8
    __device__ __forceinline__ void quantize_step(const Sequence& s, const State& state, int t)
    {
        const float* x = static_cast<const float*>(s.input) + time_index(s, t) * s.width;
        const float dx = quantize(x, s.width, state.qx);
        const float dh = quantize(state.previous, s.outputs, state.qh);
        if (threadIdx.x == 0)
        {
            state.descales[0] = dx;
            state.descales[1] = dh;
        }
    }
#endif

    template<typename T>
    __device__ __forceinline__ void emit_hidden(const Sequence& s, const State& state, int t, int q, float value)
    {
        const int index = blockIdx.y * s.outputs + q;
        state.next[q] = value;
        static_cast<T*>(s.output)[time_index(s, t) * gridDim.y * s.outputs + index] = value;
        if (s.final_hidden && t + 1 == s.steps)
            static_cast<T*>(s.final_hidden)[index] = value;
    }

    template<typename T, bool quantized, int lanes>
    __device__ __forceinline__ void update(const Sequence& s, const State& state, int t)
    {
        const int q = (blockIdx.x * blockDim.x + threadIdx.x) / lanes;
        const int dir = blockIdx.y;
        const int n = s.outputs;
        const int units = s.hidden_size;
        if (q >= units)
            return;

        const int width = s.width;
        const T* x = static_cast<const T*>(s.input) + time_index(s, t) * width;
        float input_dot[4];
        float hidden_dot[4];
        #pragma unroll
        for (int gate = 0; gate < 4; gate++)
        {
            const int row = (dir * 4 + gate) * units + q;
#if NCNN_INT8
            if (quantized)
            {
                const int ix = integer_dot<lanes>(state.qx, static_cast<const signed char*>(s.input_weights) + row * width, width, s.packed_dot);
                const int ih = integer_dot<lanes>(state.qh, static_cast<const signed char*>(s.recurrent_weights) + row * n, n, s.packed_dot);
                input_dot[gate] = __fmul_rn((float)ix, state.descales[0] * s.input_descales[row]);
                hidden_dot[gate] = __fmul_rn((float)ih, state.descales[1] * s.recurrent_descales[row]);
            }
            else
#endif
            {
                input_dot[gate] = dot<lanes>(x, static_cast<const T*>(s.input_weights) + row * width, width);
                hidden_dot[gate] = dot<lanes>(state.previous, static_cast<const T*>(s.recurrent_weights) + row * n, n);
            }
        }
        if (threadIdx.x % lanes != 0)
            return;

        const float* b = s.bias + dir * 4 * units + q;
        const float in = sigmoid(b[0] + input_dot[0] + hidden_dot[0]);
        const float forget = sigmoid(b[units] + input_dot[1] + hidden_dot[1]);
        const float out = sigmoid(b[2 * units] + input_dot[2] + hidden_dot[2]);
        const float candidate = tanhf(b[3 * units] + input_dot[3] + hidden_dot[3]);
        const float cell = forget * state.cell[q] + in * candidate;
        state.cell[q] = cell;
        if (s.final_cell && t + 1 == s.steps)
            static_cast<T*>(s.final_cell)[dir * units + q] = cell;
        const float value = out * tanhf(cell);
        if (units != n)
        {
            state.unprojected[q] = value;
            return;
        }
        emit_hidden<T>(s, state, t, q, value);
    }

    template<typename T, int lanes>
    __device__ __forceinline__ void project(const Sequence& s, const State& state, int t)
    {
        const int q = (blockIdx.x * blockDim.x + threadIdx.x) / lanes;
        if (q >= s.outputs)
            return;

        const T* row = static_cast<const T*>(s.projection) + (blockIdx.y * s.outputs + q) * s.hidden_size;
        const float value = dot<lanes>(state.unprojected, row, s.hidden_size);
        if (threadIdx.x % lanes == 0)
            emit_hidden<T>(s, state, t, q, value);
    }

    // The entire sequence fits one block per direction. Keep the recurrence
    // in shared memory and synchronize only when the next step needs it.
    template<typename T, bool quantized>
    __global__ void __launch_bounds__(1024) lstm_scan_kernel(Sequence s)
    {
        extern __shared__ float local[];
        State initial(s, local, 0);
        initial.initialize<T>(s);
        __syncthreads();
        for (int t = 0; t < s.steps; t++)
        {
            State state(s, local, t);
#if NCNN_INT8
            if (quantized)
            {
                quantize_step(s, state, t);
                __syncthreads();
            }
#endif
            update<T, quantized, 8>(s, state, t);
            if (s.hidden_size != s.outputs)
            {
                __syncthreads();
                project<T, 8>(s, state, t);
            }
            __syncthreads();
        }
    }

    // The general path distributes rows across SMs. A kernel boundary on
    // the caller's stream makes each state visible to the next step.
    template<typename T, bool quantized>
    __global__ void lstm_prepare_kernel(Sequence s, int t)
    {
        State state(s, s.workspace + blockIdx.y * s.stride, t);
        if (t == 0)
            state.initialize<T>(s);
#if NCNN_INT8
        if (quantized)
        {
            __syncthreads();
            quantize_step(s, state, t);
        }
#endif
    }

    template<typename T, bool quantized>
    __global__ void lstm_kernel(Sequence s, int t)
    {
        State state(s, s.workspace + blockIdx.y * s.stride, t);
        update<T, quantized, 32>(s, state, t);
    }

    template<typename T>
    __global__ void lstm_projection_kernel(Sequence s, int t)
    {
        State state(s, s.workspace + blockIdx.y * s.stride, t);
        project<T, 32>(s, state, t);
    }

    static int check_launch()
    {
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA LSTM forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    template<typename T, bool quantized>
    static int launch(Sequence& s, int directions, cudaStream_t stream, const Option& opt)
    {
        // Two FP32 hidden states, a cell vector, optional projection input and dynamic INT8 scratch.
        size_t words = 2u * s.outputs + (s.outputs == s.hidden_size ? 1u : 2u) * s.hidden_size;
        if (quantized)
            words += 2u + (s.width + 3u) / 4 + (s.outputs + 3u) / 4;
        const dim3 by_direction(1, directions);
        const int rows = s.hidden_size > s.outputs ? s.hidden_size : s.outputs;
        // Eight lanes per row, at most 32 warps and 32 input elements per lane.
        if (rows <= 128 && s.width <= 256)
        {
            const int threads_per_block = (rows * 8 + 31) & ~31;
            lstm_scan_kernel<T, quantized><<<by_direction, threads_per_block, words * sizeof(float), stream>>>(s);
            return check_launch();
        }

        CudaMat workspace;
        if (words <= INT_MAX / directions)
            workspace.create((int)words, directions, 4u, opt.workspace_cudaallocator);
        if (workspace.empty())
        {
            NCNN_LOGE("  *  CUDA LSTM forward failed  state workspace allocation failed");
            return -100;
        }
        s.workspace = static_cast<float*>(workspace.gpu_data);
        s.stride = workspace.w;
        const int threads_per_block = 128;
        const int rows_per_block = threads_per_block / 32;
        const dim3 blocks_per_grid((s.hidden_size - 1) / rows_per_block + 1, directions);
        for (int t = 0; t < s.steps; t++)
        {
            if (t == 0 || quantized)
            {
                lstm_prepare_kernel<T, quantized><<<by_direction, threads_per_block, 0, stream>>>(s, t);
                if (check_launch() != 0)
                    return -1;
            }
            lstm_kernel<T, quantized><<<blocks_per_grid, threads_per_block, 0, stream>>>(s, t);
            if (check_launch() != 0)
                return -1;
            if (s.hidden_size != s.outputs)
            {
                const dim3 projection_blocks((s.outputs - 1) / rows_per_block + 1, directions);
                lstm_projection_kernel<T><<<projection_blocks, threads_per_block, 0, stream>>>(s, t);
                if (check_launch() != 0)
                    return -1;
            }
        }
        return 0;
    }

    } // namespace

    int lstm_cuda(const CudaMat* input_blobs, CudaMat* output_blobs, bool initial_state, bool final_state,
                 const LSTMCudaModel& model, int direction, int hidden_size, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA LSTM forward failed  get_stream returned %d", ret);
            return ret;
        }

        const int directions = direction == 2 ? 2 : 1;
        Sequence s = {};
        s.input = input_blobs[0].gpu_data;
        s.initial_hidden = initial_state ? input_blobs[1].gpu_data : nullptr;
        s.initial_cell = initial_state ? input_blobs[2].gpu_data : nullptr;
        s.output = output_blobs[0].gpu_data;
        s.final_hidden = final_state ? output_blobs[1].gpu_data : nullptr;
        s.final_cell = final_state ? output_blobs[2].gpu_data : nullptr;
        s.projection = model.projection.gpu_data;
        s.hidden_size = hidden_size;
        s.input_weights = model.input_weights.gpu_data;
        s.recurrent_weights = model.recurrent_weights.gpu_data;
        s.bias = static_cast<const float*>(model.bias.gpu_data);
#if NCNN_INT8
        s.input_descales = static_cast<const float*>(model.input_descales.gpu_data);
        s.recurrent_descales = static_cast<const float*>(model.recurrent_descales.gpu_data);
#endif
        s.width = input_blobs[0].w;
        s.steps = input_blobs[0].h;
        s.outputs = output_blobs[0].w / directions;
        s.direction = direction;
        s.packed_dot = opt.use_int8_storage && opt.use_int8_arithmetic;
#if NCNN_INT8
        if (model.input_weights.elemsize == 1u)
            return launch<float, true>(s, directions, stream, opt);
#endif
        if (input_blobs[0].elemsize == 4u)
            return launch<float, false>(s, directions, stream, opt);
        if (opt.use_bf16_storage)
            return launch<Storage16<true>, false>(s, directions, stream, opt);
        return launch<Storage16<false>, false>(s, directions, stream, opt);
    }

} // namespace ncnn
#endif // NCNN_CUDA
