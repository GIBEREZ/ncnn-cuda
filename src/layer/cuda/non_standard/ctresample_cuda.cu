// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctresample_cuda.h"

#if NCNN_CUDA

#include "command.h"
#include <cuda_runtime.h>
#include <new>
#include <type_traits>

namespace ncnn {

    struct CTResampleGrid
    {
        const float* Data;
        int W, H, D;
        CTResampleVector InverseSpacing;
    };

    static __device__ inline bool ctresample_spatial_finite(float value)
    {
        return isfinite(value);
    }

    static __device__ inline bool ctresample_finite(CTResampleVector V)
    {
        return ctresample_spatial_finite(V.X) && ctresample_spatial_finite(V.Y) && ctresample_spatial_finite(V.Z);
    }

    // The kernel fills InverseSpacing before sampling.
    static CTResampleGrid ctresample_make_grid(const void* Data, int W, int H, int D)
    {
        return {static_cast<const float*>(Data), W, H, D, {}};
    }

    // The inverse map stores origin and three axis vectors in input millimeters.
    static __device__ inline bool ctresample_set_transform(CTResampleSettings& S, const float* values)
    {
        S.OriginMm = {values[0], values[1], values[2]};
        S.AxisXmm = {values[3], values[4], values[5]};
        S.AxisYmm = {values[6], values[7], values[8]};
        S.AxisZmm = {values[9], values[10], values[11]};
        const auto& A = S.AxisXmm;
        const auto& B = S.AxisYmm;
        const auto& C = S.AxisZmm;
        if (!ctresample_finite(S.OriginMm) || !ctresample_finite(A) || !ctresample_finite(B) || !ctresample_finite(C))
            return false;

        // Allow shear and reflections but reject nearly coplanar axes using double precision.
        const double Det = A.X * (double(B.Y) * C.Z - double(B.Z) * C.Y)
            - A.Y * (double(B.X) * C.Z - double(B.Z) * C.X)
            + A.Z * (double(B.X) * C.Y - double(B.Y) * C.X);
        const double AA = double(A.X) * A.X + double(A.Y) * A.Y + double(A.Z) * A.Z;
        const double BB = double(B.X) * B.X + double(B.Y) * B.Y + double(B.Z) * B.Z;
        const double CC = double(C.X) * C.X + double(C.Y) * C.Y + double(C.Z) * C.Z;
        return Det * Det > 1.e-12 * AA * BB * CC;
    }

    // Reserve a quiet NaN payload for invalid parameters in all output elements.
    // Downstream CT layers can check the first element without rejecting ordinary NaNs.
    static constexpr unsigned int CTResampleParamErrorBits = 0x7fc04354u;

    static __device__ inline float ctresample_invalid_value()
    {
        return __uint_as_float(CTResampleParamErrorBits);
    }

    static __device__ inline bool ctresample_invalid_input(const float* data)
    {
        return data && __float_as_uint(data[0]) == CTResampleParamErrorBits;
    }

    // Parameter structs have default member initializers. Construct one shared copy
    // per block before applying dynamic overrides and synchronizing the readers.
    template<class T>
    struct CTResampleSharedParams
    {
        static_assert(std::is_trivially_copyable_v<T>);
        alignas(T) unsigned char storage[sizeof(T)];

        __device__ T& init(const T& defaults)
        {
            return *(::new (static_cast<void*>(storage)) T(defaults));
        }

        __device__ const T& get() const
        {
            return *reinterpret_cast<const T*>(storage);
        }
    };

    static __device__ inline CTResampleVector ctresample_inverse_spacing(CTResampleVector S)
    {
        return {1.f / S.X, 1.f / S.Y, 1.f / S.Z};
    }

    // Extend the nearest center across the half-voxel margin at each face.
    static __device__ inline CTResampleVector ctresample_to_index(const CTResampleGrid& G, CTResampleVector Pmm)
    {
        return {Pmm.X * G.InverseSpacing.X, Pmm.Y * G.InverseSpacing.Y, Pmm.Z * G.InverseSpacing.Z};
    }

    static __device__ inline CTResampleVector ctresample_clamp_index(const CTResampleGrid& G, CTResampleVector Q)
    {
        return {fminf(fmaxf(Q.X, 0.f), float(G.W - 1)), fminf(fmaxf(Q.Y, 0.f), float(G.H - 1)),
            fminf(fmaxf(Q.Z, 0.f), float(G.D - 1))};
    }

    static __device__ inline float ctresample_blend(float A, float B, float T)
    {
        return T == 0.f ? A : fmaf(T, B - A, A);
    }

    static __device__ inline float ctresample_sample_index(const CTResampleGrid& G, CTResampleVector Q, bool Nearest)
    {
        const auto I = ctresample_clamp_index(G, Q);
        const float Bias = Nearest ? 0.5f : 0.f;
        const int X = min(__float2uint_rd(I.X + Bias), unsigned(G.W - 1));
        const int Y = min(__float2uint_rd(I.Y + Bias), unsigned(G.H - 1));
        const int Z = min(__float2uint_rd(I.Z + Bias), unsigned(G.D - 1));
        const float* V = G.Data + (Z * G.H + Y) * G.W + X;
        if (Nearest)
            return V[0];

        const int Dx = X + 1 < G.W ? 1 : 0;
        const int Dy = Y + 1 < G.H ? G.W : 0;
        const int Dz = Z + 1 < G.D ? G.W * G.H : 0;
        const float Tx = I.X - X, Ty = I.Y - Y;
        const float A = ctresample_blend(ctresample_blend(V[0], V[Dx], Tx), ctresample_blend(V[Dy], V[Dy + Dx], Tx), Ty);
        V += Dz;
        const float B = ctresample_blend(ctresample_blend(V[0], V[Dx], Tx), ctresample_blend(V[Dy], V[Dy + Dx], Tx), Ty);
        return ctresample_blend(A, B, I.Z - Z);
    }

    static __device__ inline float ctresample_sample_or_fill(const CTResampleGrid& G, CTResampleVector Pmm, bool Nearest, float FillHU)
    {
        const auto Q = ctresample_to_index(G, Pmm);
        if (Q.X >= -0.5f && Q.X <= G.W - 0.5f && Q.Y >= -0.5f && Q.Y <= G.H - 0.5f &&
            Q.Z >= -0.5f && Q.Z <= G.D - 0.5f)
            return ctresample_sample_index(G, Q, Nearest);
        return FillHU;
    }

    static __global__ void ctresample_kernel(CTResampleGrid Grid, CTResampleVector Spacing,
        const __grid_constant__ CTResampleSettings Defaults, const float* Params, float* Output)
    {
        __shared__ CTResampleSharedParams<CTResampleSettings> Shared;
        __shared__ bool Valid;
        if (Params)
        {
            if (threadIdx.x == 0)
                Valid = ctresample_set_transform(Shared.init(Defaults), Params);
            __syncthreads();
        }
        const int I = blockIdx.x * blockDim.x + threadIdx.x;
        if (I >= Defaults.Width * Defaults.Height * Defaults.Depth)
            return;
        if ((Params && !Valid) || ctresample_invalid_input(Grid.Data))
        {
            Output[I] = ctresample_invalid_value();
            return;
        }

        Grid.InverseSpacing = ctresample_inverse_spacing(Spacing);
        const auto& S = Params ? Shared.get() : Defaults;
        const int X = I % S.Width, Y = I / S.Width % S.Height, Z = I / (S.Width * S.Height);
        const CTResampleVector P{
            S.OriginMm.X + X * S.AxisXmm.X + Y * S.AxisYmm.X + Z * S.AxisZmm.X,
            S.OriginMm.Y + X * S.AxisXmm.Y + Y * S.AxisYmm.Y + Z * S.AxisZmm.Y,
            S.OriginMm.Z + X * S.AxisXmm.Z + Y * S.AxisYmm.Z + Z * S.AxisZmm.Z};
        Output[I] = ctresample_sample_or_fill(Grid, P, S.Nearest, S.FillHU);
    }

    int ctresample_cuda(const CudaMat& input_blob, CudaMat& output_blob, CTResampleVector spacing,
        const CTResampleSettings& spatial, const float* params, CudaCompute& cmd, const Option& /*opt*/)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTResample forward failed  get_stream returned %d", ret);
            return ret;
        }

        const auto grid = ctresample_make_grid(input_blob.gpu_data, input_blob.w, input_blob.h, input_blob.d);
        const int count = spatial.Width * spatial.Height * spatial.Depth;
        const int threads_per_block = 256;
        const int blocks_per_grid = (count - 1) / threads_per_block + 1;
        ctresample_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            grid, spacing, spatial, params, static_cast<float*>(output_blob.gpu_data));

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTResample forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -2;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
