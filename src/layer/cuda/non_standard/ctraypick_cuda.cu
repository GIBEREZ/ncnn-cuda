// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctraypick_cuda.h"

#if NCNN_CUDA

#include "command.h"
#include <cuda_runtime.h>
#include <cfloat>
#include <new>
#include <type_traits>

namespace ncnn {

    static __device__ inline bool ctraypick_spatial_finite(float value)
    {
        return isfinite(value);
    }

    static __device__ inline bool ctraypick_finite(CTRayPickVector V)
    {
        return ctraypick_spatial_finite(V.X) && ctraypick_spatial_finite(V.Y) && ctraypick_spatial_finite(V.Z);
    }

    // Reserve a quiet NaN payload for invalid parameters in all output elements.
    // Downstream CT layers can check the first element without rejecting ordinary NaNs.
    static constexpr unsigned int CTRayPickParamErrorBits = 0x7fc04354u;

    static __device__ inline float ctraypick_invalid_value()
    {
        return __uint_as_float(CTRayPickParamErrorBits);
    }

    static __device__ inline bool ctraypick_invalid_input(const float* data)
    {
        return data && __float_as_uint(data[0]) == CTRayPickParamErrorBits;
    }

    static __device__ inline bool ctraypick_finite_params(const float* values, int count)
    {
        for (int i = 0; i < count; ++i)
            if (!isfinite(values[i]))
                return false;
        return true;
    }

    // Parameter structs have default member initializers. Construct one shared copy
    // per block before applying dynamic overrides and synchronizing the readers.
    template<class T>
    struct CTRayPickSharedParams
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

    // Smooth frame feedback with a square root and restore the base step when idle.
    static __device__ inline float ctraypick_sampling_step_mm(float Base, const CTRayPickSamplingSettings& S)
    {
        if (S.Quality == CTRayPickQuality::Maximum)
            return 0.5f * Base;
        if (S.Quality != CTRayPickQuality::Adaptive || !S.Interacting || S.LastFrameMs == 0.f)
            return Base;
        const float Previous = S.LastStepMm > 0.f ? S.LastStepMm : Base;
        const float Ratio = S.LastFrameMs * (S.TargetFPS / 1000.f);
        return fminf(Base * S.MaxStepScale, fmaxf(Base, Previous * sqrtf(Ratio)));
    }

    static constexpr int CTRayPickMaxRaySteps = 16384;

    // Clip relative to voxel boundaries and use the same step limit for both paths.
    static __device__ inline bool ctraypick_set_ray_bounds(CTRayPickFrame& Frame)
    {
        auto& S = Frame.Settings;
        const auto& G = Frame.Primary.Grid;
        const auto Spacing = S.SpacingMm;
        const auto Lo = S.ClipMin;
        const auto Hi = S.ClipMax;
        S.StepMm = ctraypick_sampling_step_mm(S.StepMm, S.Sampling);
        Frame.MinMm = {(Lo.X * G.W - 0.5f) * Spacing.X, (Lo.Y * G.H - 0.5f) * Spacing.Y,
            (Lo.Z * G.D - 0.5f) * Spacing.Z};
        Frame.MaxMm = {(Hi.X * G.W - 0.5f) * Spacing.X, (Hi.Y * G.H - 0.5f) * Spacing.Y,
            (Hi.Z * G.D - 0.5f) * Spacing.Z};
        // Reject rays that could silently truncate the visible volume at the step limit.
        const double X = double(G.W) * Spacing.X * (Hi.X - Lo.X);
        const double Y = double(G.H) * Spacing.Y * (Hi.Y - Lo.Y);
        const double Z = double(G.D) * Spacing.Z * (Hi.Z - Lo.Z);
        const double Limit = double(CTRayPickMaxRaySteps) * S.StepMm;
        return ctraypick_finite(Frame.MinMm) && ctraypick_finite(Frame.MaxMm) && S.StepMm > 0.f &&
            X * X + Y * Y + Z * Z <= Limit * Limit;
    }

    static __device__ inline CTRayPickVector ctraypick_inverse_spacing(CTRayPickVector S)
    {
        return {1.f / S.X, 1.f / S.Y, 1.f / S.Z};
    }

    // Extend the nearest center across the half-voxel margin at each face.
    static __device__ inline CTRayPickVector ctraypick_to_index(const CTRayPickGrid& G, CTRayPickVector Pmm)
    {
        return {Pmm.X * G.InverseSpacing.X, Pmm.Y * G.InverseSpacing.Y, Pmm.Z * G.InverseSpacing.Z};
    }

    static __device__ inline CTRayPickVector ctraypick_clamp_index(const CTRayPickGrid& G, CTRayPickVector Q)
    {
        return {fminf(fmaxf(Q.X, 0.f), float(G.W - 1)), fminf(fmaxf(Q.Y, 0.f), float(G.H - 1)),
            fminf(fmaxf(Q.Z, 0.f), float(G.D - 1))};
    }

    static __device__ inline float ctraypick_blend(float A, float B, float T)
    {
        return T == 0.f ? A : fmaf(T, B - A, A);
    }

    static __device__ inline float ctraypick_sample_index(const CTRayPickGrid& G, CTRayPickVector Q, bool Nearest)
    {
        const auto I = ctraypick_clamp_index(G, Q);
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
        const float A = ctraypick_blend(ctraypick_blend(V[0], V[Dx], Tx), ctraypick_blend(V[Dy], V[Dy + Dx], Tx), Ty);
        V += Dz;
        const float B = ctraypick_blend(ctraypick_blend(V[0], V[Dx], Tx), ctraypick_blend(V[Dy], V[Dy + Dx], Tx), Ty);
        return ctraypick_blend(A, B, I.Z - Z);
    }

    static __device__ inline float ctraypick_sample(const CTRayPickGrid& G, CTRayPickVector Pmm, bool Nearest)
    {
        return ctraypick_sample_index(G, ctraypick_to_index(G, Pmm), Nearest);
    }

    static __device__ inline float ctraypick_dot(CTRayPickVector A, CTRayPickVector B)
    {
        return A.X * B.X + A.Y * B.Y + A.Z * B.Z;
    }

    // Intersect with each half-space. Reject parallel rays only when outside.
    static __device__ inline bool ctraypick_clip_ray(const CTRayPickSpatialSettings& S, CTRayPickVector OriginMm,
        CTRayPickVector Dir, float& Near, float& Far)
    {
        for (int I = 0; I < S.PlaneCount; ++I)
        {
            const auto& Plane = S.Planes[I];
            const float Slope = ctraypick_dot(Plane.Normal, Dir);
            const float Required = Plane.OffsetMm - ctraypick_dot(Plane.Normal, OriginMm);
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

    static __device__ inline bool ctraypick_intersect_axis(float O, float D, float Lo, float Hi, float& Near, float& Far)
    {
        if (D == 0.f)
            return O >= Lo && O <= Hi;
        const float T0 = (Lo - O) / D;
        const float T1 = (Hi - O) / D;
        Near = fmaxf(Near, fminf(T0, T1));
        Far = fminf(Far, fmaxf(T0, T1));
        return Near < Far;
    }

    static __device__ inline bool ctraypick_make_ray(const CTRayPickFrame& Frame, float U, float V,
        CTRayPickVector& O, CTRayPickVector& D)
    {
        const auto& S = Frame.Settings;
        O = S.EyeMm;
        D = S.ForwardMm;
        CTRayPickVector& Shift = S.Orthographic ? O : D;
        Shift.X += U * S.SpanXmm.X + V * S.SpanYmm.X;
        Shift.Y += U * S.SpanXmm.Y + V * S.SpanYmm.Y;
        Shift.Z += U * S.SpanXmm.Z + V * S.SpanYmm.Z;
        const float Inv = rsqrtf(ctraypick_dot(D, D));
        if (!isfinite(Inv) || Inv <= 0.f)
            return false;
        D = {D.X * Inv, D.Y * Inv, D.Z * Inv};
        return true;
    }

    static __device__ inline bool ctraypick_intersect_box(const CTRayPickFrame& Frame, CTRayPickVector O, CTRayPickVector D,
        float MinZ, float MaxZ, float& Near, float& Far)
    {
        return MinZ < MaxZ && ctraypick_intersect_axis(O.X, D.X, Frame.MinMm.X, Frame.MaxMm.X, Near, Far) &&
            ctraypick_intersect_axis(O.Y, D.Y, Frame.MinMm.Y, Frame.MaxMm.Y, Near, Far) &&
            ctraypick_intersect_axis(O.Z, D.Z, MinZ, MaxZ, Near, Far) &&
            ctraypick_clip_ray(Frame.Settings.Spatial, O, D, Near, Far);
    }

    static __device__ inline float4 ctraypick_lookup_rgba(const CTRayPickVolume& V, float HU)
    {
        const float Index = __saturatef((HU - V.MinHU) * V.InvRange) * V.Last;
        const int K = min(int(Index), V.Last - 1);
        const float T = Index - K;
        const float4* Table = reinterpret_cast<const float4*>(V.Table);
        const float4 A = Table[K], B = Table[K + 1];
        return make_float4(ctraypick_blend(A.x, B.x, T), ctraypick_blend(A.y, B.y, T), ctraypick_blend(A.z, B.z, T),
            __saturatef(ctraypick_blend(A.w, B.w, T)));
    }

    // Both paths compute sampling distance, HU mapping and clipping on device.
    static __device__ inline bool ctraypick_prepare_rays(CTRayPickFrame& Frame)
    {
        Frame.Primary.Grid.InverseSpacing = ctraypick_inverse_spacing(Frame.Settings.SpacingMm);
        if (Frame.Primary.Table)
            Frame.Primary.InvRange = 1.f / (Frame.Primary.MaxHU - Frame.Primary.MinHU);
        return ctraypick_set_ray_bounds(Frame);
    }

    // Use one block to find the first visible sample along the picking ray.
    static __global__ void ctraypick_kernel(const __grid_constant__ CTRayPickFrame base, const float* ray)
    {
        __shared__ CTRayPickSharedParams<CTRayPickFrame> shared_frame;
        __shared__ CTRayPickVector eye, direction;
        __shared__ float near_mm, far_mm;
        __shared__ int first;
        __shared__ bool valid, hit_box;
        if (threadIdx.x == 0)
        {
            auto& frame = shared_frame.init(base);
            auto& settings = frame.Settings;
            const auto s = settings.SpacingMm;
            settings.StepMm = 0.5f * fminf(s.X, fminf(s.Y, s.Z));
            settings.EyeMm = {ray[0], ray[1], ray[2]};
            settings.ForwardMm = {ray[3], ray[4], ray[5]};
            first = CTRayPickMaxRaySteps;
            near_mm = 0.f;
            far_mm = FLT_MAX;
            valid = ctraypick_finite_params(ray, 6) && !ctraypick_invalid_input(frame.Primary.Grid.Data) &&
                !ctraypick_invalid_input(frame.Primary.Table) && ctraypick_prepare_rays(frame) &&
                ctraypick_make_ray(frame, 0.f, 0.f, eye, direction);
            hit_box = valid && ctraypick_intersect_box(frame, eye, direction, frame.MinMm.Z, frame.MaxMm.Z, near_mm, far_mm);
        }
        __syncthreads();
        if (!hit_box)
        {
            if (threadIdx.x == 0)
                base.Output[0] = valid ? -1.f : ctraypick_invalid_value();
            return;
        }

        const auto& frame = shared_frame.get();
        const auto& volume = frame.Primary;
        const float step = frame.Settings.StepMm;
        const float length = far_mm - near_mm;
        for (int i = threadIdx.x; i < CTRayPickMaxRaySteps; i += blockDim.x)
        {
            const float start = i * step;
            if (start >= length)
                break;
            const float t = near_mm + start + 0.5f * fminf(step, length - start);
            const CTRayPickVector p{fmaf(direction.X, t, eye.X), fmaf(direction.Y, t, eye.Y),
                fmaf(direction.Z, t, eye.Z)};
            const float hu = ctraypick_sample(volume.Grid, p, false);
            if (isfinite(hu) && ctraypick_lookup_rgba(volume, hu).w >= 0.01f)
            {
                atomicMin(&first, i);
                break;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0)
        {
            if (first == CTRayPickMaxRaySteps)
            {
                base.Output[0] = -1.f;
                return;
            }
            const float start = first * step;
            const float t = near_mm + start + 0.5f * fminf(step, length - start);
            const float z = fmaf(direction.Z, t, eye.Z) * volume.Grid.InverseSpacing.Z;
            base.Output[0] = fminf(float(volume.Grid.D - 1), fmaxf(0.f, floorf(z + 0.5f)));
        }
    }

    int ctraypick_cuda(const CTRayPickFrame& frame, const float* ray, CudaCompute& cmd, const Option& /*opt*/)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTRayPick forward failed  get_stream returned %d", ret);
            return ret;
        }

        const int threads_per_block = 128;
        const int blocks_per_grid = 1;
        ctraypick_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(frame, ray);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTRayPick forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -2;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
