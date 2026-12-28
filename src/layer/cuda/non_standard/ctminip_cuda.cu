// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctminip_cuda.h"

#if NCNN_CUDA

#include "command.h"
#include <cuda_runtime.h>
#include <cfloat>
#include <new>
#include <type_traits>

namespace ncnn {

    static __device__ inline bool ctminip_spatial_finite(float value)
    {
        return isfinite(value);
    }

    static __device__ inline bool ctminip_finite(CTMinIPVector V)
    {
        return ctminip_spatial_finite(V.X) && ctminip_spatial_finite(V.Y) && ctminip_spatial_finite(V.Z);
    }

    static __device__ inline bool ctminip_valid_planes(const CTMinIPSpatialSettings& S)
    {
        if (S.PlaneCount < 0 || S.PlaneCount > int(sizeof(S.Planes) / sizeof(S.Planes[0])))
            return false;
        for (int I = 0; I < S.PlaneCount; ++I)
        {
            const auto& N = S.Planes[I].Normal;
            if (!ctminip_finite(N) || (N.X == 0.f && N.Y == 0.f && N.Z == 0.f) || !ctminip_spatial_finite(S.Planes[I].OffsetMm))
                return false;
        }
        return true;
    }

    // Six box bounds followed by zero or more groups of plane normal XYZ and offset in mm.
    static __device__ inline bool ctminip_set_clip(const float* values, int count, CTMinIPVector& lo, CTMinIPVector& hi,
        CTMinIPSpatialSettings& settings)
    {
        if (!values || count < 6 || (count - 6) % 4 != 0 ||
            (count - 6) / 4 > int(sizeof(settings.Planes) / sizeof(settings.Planes[0])))
            return false;
        for (int i = 0; i < 3; ++i)
            if (!(0.f <= values[i] && values[i] < values[i + 3] && values[i + 3] <= 1.f))
                return false;

        lo = {values[0], values[1], values[2]};
        hi = {values[3], values[4], values[5]};
        settings.PlaneCount = (count - 6) / 4;
        for (int i = 0; i < settings.PlaneCount; ++i)
        {
            const float* plane = values + 6 + 4 * i;
            settings.Planes[i] = {{plane[0], plane[1], plane[2]}, plane[3]};
        }
        return ctminip_valid_planes(settings);
    }

    // Reserve a quiet NaN payload for invalid parameters in all output elements.
    // Downstream CT layers can check the first element without rejecting ordinary NaNs.
    static constexpr unsigned int CTMinIPParamErrorBits = 0x7fc04354u;

    static __device__ inline float ctminip_invalid_value()
    {
        return __uint_as_float(CTMinIPParamErrorBits);
    }

    static __device__ inline bool ctminip_invalid_input(const float* data)
    {
        return data && __float_as_uint(data[0]) == CTMinIPParamErrorBits;
    }

    static __device__ inline bool ctminip_valid_flag(float value)
    {
        return value == 0.f || value == 1.f;
    }

    static __device__ inline bool ctminip_finite_params(const float* values, int count)
    {
        for (int i = 0; i < count; ++i)
            if (!isfinite(values[i]))
                return false;
        return true;
    }

    // Parameter structs have default member initializers. Construct one shared copy
    // per block before applying dynamic overrides and synchronizing the readers.
    template<class T>
    struct CTMinIPSharedParams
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

    static __device__ inline bool ctminip_valid_sampling(float Step, const CTMinIPSamplingSettings& S)
    {
        return (S.Quality == CTMinIPQuality::Normal || S.Quality == CTMinIPQuality::Adaptive ||
                S.Quality == CTMinIPQuality::Maximum) &&
            Step > 0.f && isfinite(Step) && isfinite(1.f / Step) &&
            S.TargetFPS > 0.f && isfinite(S.TargetFPS) &&
            S.MaxStepScale >= 1.f && isfinite(S.MaxStepScale * Step) &&
            S.LastFrameMs >= 0.f && isfinite(S.LastFrameMs) &&
            S.LastStepMm >= 0.f && isfinite(S.LastStepMm);
    }

    // Smooth frame feedback with a square root and restore the base step when idle.
    static __device__ inline float ctminip_sampling_step_mm(float Base, const CTMinIPSamplingSettings& S)
    {
        if (S.Quality == CTMinIPQuality::Maximum)
            return 0.5f * Base;
        if (S.Quality != CTMinIPQuality::Adaptive || !S.Interacting || S.LastFrameMs == 0.f)
            return Base;
        const float Previous = S.LastStepMm > 0.f ? S.LastStepMm : Base;
        const float Ratio = S.LastFrameMs * (S.TargetFPS / 1000.f);
        return fminf(Base * S.MaxStepScale, fmaxf(Base, Previous * sqrtf(Ratio)));
    }

    static constexpr int CTMinIPMaxRaySteps = 16384;

    static constexpr int CTMinIPFrameCount = 24;

    // Clip relative to voxel boundaries and use the same step limit for both paths.
    static __device__ inline bool ctminip_set_ray_bounds(CTMinIPFrame& Frame)
    {
        auto& S = Frame.Settings;
        const auto& G = Frame.Primary.Grid;
        const auto Spacing = S.SpacingMm;
        const auto Lo = S.ClipMin;
        const auto Hi = S.ClipMax;
        S.StepMm = ctminip_sampling_step_mm(S.StepMm, S.Sampling);
        Frame.MinMm = {(Lo.X * G.W - 0.5f) * Spacing.X, (Lo.Y * G.H - 0.5f) * Spacing.Y,
            (Lo.Z * G.D - 0.5f) * Spacing.Z};
        Frame.MaxMm = {(Hi.X * G.W - 0.5f) * Spacing.X, (Hi.Y * G.H - 0.5f) * Spacing.Y,
            (Hi.Z * G.D - 0.5f) * Spacing.Z};
        // Reject rays that could silently truncate the visible volume at the step limit.
        const double X = double(G.W) * Spacing.X * (Hi.X - Lo.X);
        const double Y = double(G.H) * Spacing.Y * (Hi.Y - Lo.Y);
        const double Z = double(G.D) * Spacing.Z * (Hi.Z - Lo.Z);
        const double Limit = double(CTMinIPMaxRaySteps) * S.StepMm;
        return ctminip_finite(Frame.MinMm) && ctminip_finite(Frame.MaxMm) && S.StepMm > 0.f &&
            X * X + Y * Y + Z * Z <= Limit * Limit;
    }

    static __device__ inline CTMinIPVector ctminip_inverse_spacing(CTMinIPVector S)
    {
        return {1.f / S.X, 1.f / S.Y, 1.f / S.Z};
    }

    // Extend the nearest center across the half-voxel margin at each face.
    static __device__ inline CTMinIPVector ctminip_to_index(const CTMinIPGrid& G, CTMinIPVector Pmm)
    {
        return {Pmm.X * G.InverseSpacing.X, Pmm.Y * G.InverseSpacing.Y, Pmm.Z * G.InverseSpacing.Z};
    }

    static __device__ inline CTMinIPVector ctminip_clamp_index(const CTMinIPGrid& G, CTMinIPVector Q)
    {
        return {fminf(fmaxf(Q.X, 0.f), float(G.W - 1)), fminf(fmaxf(Q.Y, 0.f), float(G.H - 1)),
            fminf(fmaxf(Q.Z, 0.f), float(G.D - 1))};
    }

    static __device__ inline float ctminip_blend(float A, float B, float T)
    {
        return T == 0.f ? A : fmaf(T, B - A, A);
    }

    static __device__ inline float ctminip_sample_index(const CTMinIPGrid& G, CTMinIPVector Q, bool Nearest)
    {
        const auto I = ctminip_clamp_index(G, Q);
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
        const float A = ctminip_blend(ctminip_blend(V[0], V[Dx], Tx), ctminip_blend(V[Dy], V[Dy + Dx], Tx), Ty);
        V += Dz;
        const float B = ctminip_blend(ctminip_blend(V[0], V[Dx], Tx), ctminip_blend(V[Dy], V[Dy + Dx], Tx), Ty);
        return ctminip_blend(A, B, I.Z - Z);
    }

    static __device__ inline float ctminip_sample(const CTMinIPGrid& G, CTMinIPVector Pmm, bool Nearest)
    {
        return ctminip_sample_index(G, ctminip_to_index(G, Pmm), Nearest);
    }

    static __device__ inline float ctminip_dot(CTMinIPVector A, CTMinIPVector B)
    {
        return A.X * B.X + A.Y * B.Y + A.Z * B.Z;
    }

    // Intersect with each half-space. Reject parallel rays only when outside.
    static __device__ inline bool ctminip_clip_ray(const CTMinIPSpatialSettings& S, CTMinIPVector OriginMm,
        CTMinIPVector Dir, float& Near, float& Far)
    {
        for (int I = 0; I < S.PlaneCount; ++I)
        {
            const auto& Plane = S.Planes[I];
            const float Slope = ctminip_dot(Plane.Normal, Dir);
            const float Required = Plane.OffsetMm - ctminip_dot(Plane.Normal, OriginMm);
            if (Slope == 0.f)
            {
                if (Required > 0.f)
                    return false;
            }
            else if (Slope > 0.f)
                Near = fmaxf(Near, Required / Slope);
            else
                Far = fminf(Far, Required / Slope);
        }
        return Near < Far;
    }

    // Use a consistent phase per ray while preserving the integration interval.
    static __device__ inline float ctminip_jitter(unsigned int Pixel, unsigned int Seed)
    {
        unsigned int Hash = Pixel + 0x9e3779b9u * (Seed + 1u);
        Hash = (Hash ^ (Hash >> 16)) * 0x7feb352du;
        Hash = (Hash ^ (Hash >> 15)) * 0x846ca68bu;
        Hash ^= Hash >> 16;
        return float(Hash >> 8) * (1.f / 16777216.f);
    }

    static __device__ inline bool ctminip_intersect_axis(float O, float D, float Lo, float Hi, float& Near, float& Far)
    {
        if (D == 0.f)
            return O >= Lo && O <= Hi;
        const float T0 = (Lo - O) / D;
        const float T1 = (Hi - O) / D;
        Near = fmaxf(Near, fminf(T0, T1));
        Far = fminf(Far, fmaxf(T0, T1));
        return Near < Far;
    }

    static __device__ inline bool ctminip_make_ray(const CTMinIPFrame& Frame, float U, float V,
        CTMinIPVector& O, CTMinIPVector& D)
    {
        const auto& S = Frame.Settings;
        O = S.EyeMm;
        D = S.ForwardMm;
        CTMinIPVector& Shift = S.Orthographic ? O : D;
        Shift.X += U * S.SpanXmm.X + V * S.SpanYmm.X;
        Shift.Y += U * S.SpanXmm.Y + V * S.SpanYmm.Y;
        Shift.Z += U * S.SpanXmm.Z + V * S.SpanYmm.Z;
        const float Inv = rsqrtf(ctminip_dot(D, D));
        if (!isfinite(Inv) || Inv <= 0.f)
            return false;
        D = {D.X * Inv, D.Y * Inv, D.Z * Inv};
        return true;
    }

    static __device__ inline bool ctminip_intersect_box(const CTMinIPFrame& Frame, CTMinIPVector O, CTMinIPVector D,
        float MinZ, float MaxZ, float& Near, float& Far)
    {
        return MinZ < MaxZ && ctminip_intersect_axis(O.X, D.X, Frame.MinMm.X, Frame.MaxMm.X, Near, Far) &&
            ctminip_intersect_axis(O.Y, D.Y, Frame.MinMm.Y, Frame.MaxMm.Y, Near, Far) &&
            ctminip_intersect_axis(O.Z, D.Z, MinZ, MaxZ, Near, Far) &&
            ctminip_clip_ray(Frame.Settings.Spatial, O, D, Near, Far);
    }

    static __device__ inline float4 ctminip_lookup_rgba(const CTMinIPVolume& V, float HU)
    {
        const float Index = __saturatef((HU - V.MinHU) * V.InvRange) * V.Last;
        const int K = min(int(Index), V.Last - 1);
        const float T = Index - K;
        const float4* Table = reinterpret_cast<const float4*>(V.Table);
        const float4 A = Table[K], B = Table[K + 1];
        return make_float4(ctminip_blend(A.x, B.x, T), ctminip_blend(A.y, B.y, T), ctminip_blend(A.z, B.z, T),
            __saturatef(ctminip_blend(A.w, B.w, T)));
    }

    // A single thread in each block decodes the camera, sampling and clipping vector.
    static __device__ inline bool ctminip_apply_ray_params(CTMinIPFrame& Frame)
    {
        const float* p = Frame.Params;
        auto& S = Frame.Settings;
        if (!ctminip_finite_params(p, Frame.ParamCount) || !ctminip_valid_flag(p[12]) ||
            (p[3] == 0.f && p[4] == 0.f && p[5] == 0.f))
            return false;
        S.EyeMm = {p[0], p[1], p[2]};
        S.ForwardMm = {p[3], p[4], p[5]};
        S.SpanXmm = {p[6], p[7], p[8]};
        S.SpanYmm = {p[9], p[10], p[11]};
        S.Orthographic = p[12] != 0.f;
        if (Frame.ParamCount >= CTMinIPFrameCount)
        {
            // Dynamic dimensions must agree with the statically allocated output.
            if (p[13] != S.Width || p[14] != S.Height || !(p[16] > 0.f && p[16] <= 1.f) ||
                !ctminip_valid_flag(p[17]) || !ctminip_valid_flag(p[18]) || p[19] < 0.f || p[19] >= 4294967296.f ||
                p[19] != truncf(p[19]) || !ctminip_valid_flag(p[20]) || p[23] < 0.f)
                return false;
            S.StepMm = p[15];
            S.StopOpacity = p[16];
            S.Spatial.Nearest = p[17] != 0.f;
            S.Lighting.Jitter = p[18] != 0.f;
            S.Lighting.Seed = static_cast<unsigned int>(p[19]);
            S.Sampling.Interacting = p[20] != 0.f;
            S.Sampling.LastFrameMs = p[21];
            S.Sampling.LastStepMm = p[22];
            S.SecondOpacityScale = p[23];
            if (!ctminip_valid_sampling(S.StepMm, S.Sampling))
                return false;
            if (Frame.ParamCount > CTMinIPFrameCount && !ctminip_set_clip(p + CTMinIPFrameCount,
                Frame.ParamCount - CTMinIPFrameCount, S.ClipMin, S.ClipMax, S.Spatial))
                return false;
        }
        return true;
    }

    // Both paths compute sampling distance, HU mapping and clipping on device.
    static __device__ inline bool ctminip_prepare_rays(CTMinIPFrame& Frame)
    {
        if (Frame.Params && !ctminip_apply_ray_params(Frame))
            return false;
        Frame.Primary.Grid.InverseSpacing = ctminip_inverse_spacing(Frame.Settings.SpacingMm);
        if (Frame.Primary.Table)
            Frame.Primary.InvRange = 1.f / (Frame.Primary.MaxHU - Frame.Primary.MinHU);
        return ctminip_set_ray_bounds(Frame);
    }

    static __global__ void ctminip_kernel(const __grid_constant__ CTMinIPFrame Base)
    {
        __shared__ CTMinIPSharedParams<CTMinIPFrame> Shared;
        __shared__ bool Valid;
        if (threadIdx.x == 0 && threadIdx.y == 0)
            Valid = ctminip_prepare_rays(Shared.init(Base));
        // Threads outside the image must participate in the block barrier.
        __syncthreads();
        const int X = blockIdx.x * blockDim.x + threadIdx.x;
        const int Y = blockIdx.y * blockDim.y + threadIdx.y;
        if (X >= Base.Settings.Width || Y >= Base.Settings.Height)
            return;
        const int Pixel = Y * Base.Settings.Width + X;
        if (!Valid || ctminip_invalid_input(Base.Primary.Grid.Data) || ctminip_invalid_input(Base.Primary.Table))
        {
            const int Channels = Base.Primary.Table ? 4 : 1;
            for (int c = 0; c < Channels; ++c)
                Base.Output[Pixel + c * Base.Stride] = ctminip_invalid_value();
            return;
        }
        const CTMinIPFrame& Frame = Shared.get();
        const auto& S = Frame.Settings;
        float4 Result = make_float4(0.f, 0.f, 0.f, 0.f);
        float Extremum = 0.f;
        bool Found = false;
        CTMinIPVector O, D;
        float Near = 0.f, Far = FLT_MAX;
        if (ctminip_make_ray(Frame, (X + 0.5f) / S.Width - 0.5f, (Y + 0.5f) / S.Height - 0.5f, O, D) &&
            ctminip_intersect_box(Frame, O, D, Frame.MinMm.Z, Frame.MaxMm.Z, Near, Far))
        {
            const float Phase = S.Lighting.Jitter ? ctminip_jitter(Pixel, S.Lighting.Seed) : 0.5f;
            const float Length = Far - Near;
            for (int I = 0; I < CTMinIPMaxRaySteps; ++I)
            {
                const float Start = I * S.StepMm;
                if (Start >= Length)
                    break;
                const float Delta = fminf(S.StepMm, Length - Start);
                const float T = Near + (Start + Phase * Delta);
                const CTMinIPVector P{fmaf(D.X, T, O.X), fmaf(D.Y, T, O.Y), fmaf(D.Z, T, O.Z)};
                // Find extrema in HU space before applying a potentially nonmonotonic table.
                const float HU = ctminip_sample(Frame.Primary.Grid, P, S.Spatial.Nearest);
                if (isfinite(HU))
                {
                    if (!Found || HU < Extremum)
                        Extremum = HU;
                    Found = true;
                }
            }
        }
        if (!Frame.Primary.Table)
        {
            Frame.Output[Pixel] = Found ? Extremum : S.Spatial.FillHU;
            return;
        }
        if (Found)
        {
            const float4 C = ctminip_lookup_rgba(Frame.Primary, Extremum);
            Result = make_float4(C.x * C.w, C.y * C.w, C.z * C.w, C.w);
        }
        Frame.Output[Pixel] = Result.x;
        Frame.Output[Pixel + Frame.Stride] = Result.y;
        Frame.Output[Pixel + 2 * Frame.Stride] = Result.z;
        Frame.Output[Pixel + 3 * Frame.Stride] = Result.w;
    }

    int ctminip_cuda(const CTMinIPFrame& frame, CudaCompute& cmd, const Option& /*opt*/)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTMinIP forward failed  get_stream returned %d", ret);
            return ret;
        }

        const dim3 threads_per_block(16, 16);
        const dim3 blocks_per_grid((frame.Settings.Width + 15) / 16, (frame.Settings.Height + 15) / 16);
        ctminip_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(frame);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTMinIP forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -2;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
