// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctmultivolume_cuda.h"

#if NCNN_CUDA

#include "command.h"
#include <cuda_runtime.h>
#include <cfloat>
#include <new>
#include <type_traits>

namespace ncnn {

    static __device__ inline bool ctmultivolume_spatial_finite(float value)
    {
        return isfinite(value);
    }

    static __device__ inline bool ctmultivolume_finite(CTMultiVolumeVector V)
    {
        return ctmultivolume_spatial_finite(V.X) && ctmultivolume_spatial_finite(V.Y) && ctmultivolume_spatial_finite(V.Z);
    }

    static __device__ inline bool ctmultivolume_valid_planes(const CTMultiVolumeSpatialSettings& S)
    {
        if (S.PlaneCount < 0 || S.PlaneCount > int(sizeof(S.Planes) / sizeof(S.Planes[0])))
            return false;
        for (int I = 0; I < S.PlaneCount; ++I)
        {
            const auto& N = S.Planes[I].Normal;
            if (!ctmultivolume_finite(N) || (N.X == 0.f && N.Y == 0.f && N.Z == 0.f) || !ctmultivolume_spatial_finite(S.Planes[I].OffsetMm))
                return false;
        }
        return true;
    }

    // Six box bounds followed by zero or more groups of plane normal XYZ and offset in mm.
    static __device__ inline bool ctmultivolume_set_clip(const float* values, int count, CTMultiVolumeVector& lo, CTMultiVolumeVector& hi,
        CTMultiVolumeSpatialSettings& settings)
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
        return ctmultivolume_valid_planes(settings);
    }

    // Reserve a quiet NaN payload for invalid parameters in all output elements.
    // Downstream CT layers can check the first element without rejecting ordinary NaNs.
    static constexpr unsigned int CTMultiVolumeParamErrorBits = 0x7fc04354u;

    static __device__ inline float ctmultivolume_invalid_value()
    {
        return __uint_as_float(CTMultiVolumeParamErrorBits);
    }

    static __device__ inline bool ctmultivolume_invalid_input(const float* data)
    {
        return data && __float_as_uint(data[0]) == CTMultiVolumeParamErrorBits;
    }

    static __device__ inline bool ctmultivolume_valid_flag(float value)
    {
        return value == 0.f || value == 1.f;
    }

    static __device__ inline bool ctmultivolume_finite_params(const float* values, int count)
    {
        for (int i = 0; i < count; ++i)
            if (!isfinite(values[i]))
                return false;
        return true;
    }

    // Parameter structs have default member initializers. Construct one shared copy
    // per block before applying dynamic overrides and synchronizing the readers.
    template<class T>
    struct CTMultiVolumeSharedParams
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

    static __device__ inline bool ctmultivolume_valid_sampling(float Step, const CTMultiVolumeSamplingSettings& S)
    {
        return (S.Quality == CTMultiVolumeQuality::Normal || S.Quality == CTMultiVolumeQuality::Adaptive ||
                S.Quality == CTMultiVolumeQuality::Maximum) &&
            Step > 0.f && isfinite(Step) && isfinite(1.f / Step) &&
            S.TargetFPS > 0.f && isfinite(S.TargetFPS) &&
            S.MaxStepScale >= 1.f && isfinite(S.MaxStepScale * Step) &&
            S.LastFrameMs >= 0.f && isfinite(S.LastFrameMs) &&
            S.LastStepMm >= 0.f && isfinite(S.LastStepMm);
    }

    // Smooth frame feedback with a square root and restore the base step when idle.
    static __device__ inline float ctmultivolume_sampling_step_mm(float Base, const CTMultiVolumeSamplingSettings& S)
    {
        if (S.Quality == CTMultiVolumeQuality::Maximum)
            return 0.5f * Base;
        if (S.Quality != CTMultiVolumeQuality::Adaptive || !S.Interacting || S.LastFrameMs == 0.f)
            return Base;
        const float Previous = S.LastStepMm > 0.f ? S.LastStepMm : Base;
        const float Ratio = S.LastFrameMs * (S.TargetFPS / 1000.f);
        return fminf(Base * S.MaxStepScale, fmaxf(Base, Previous * sqrtf(Ratio)));
    }

    static constexpr int CTMultiVolumeMaxRaySteps = 16384;

    static constexpr int CTMultiVolumeFrameCount = 24;

    // Clip relative to voxel boundaries and use the same step limit for both paths.
    static __device__ inline bool ctmultivolume_set_ray_bounds(CTMultiVolumeFrame& Frame)
    {
        auto& S = Frame.Settings;
        const auto& G = Frame.Primary.Grid;
        const auto Spacing = S.SpacingMm;
        const auto Lo = S.ClipMin;
        const auto Hi = S.ClipMax;
        S.StepMm = ctmultivolume_sampling_step_mm(S.StepMm, S.Sampling);
        Frame.MinMm = {(Lo.X * G.W - 0.5f) * Spacing.X, (Lo.Y * G.H - 0.5f) * Spacing.Y,
            (Lo.Z * G.D - 0.5f) * Spacing.Z};
        Frame.MaxMm = {(Hi.X * G.W - 0.5f) * Spacing.X, (Hi.Y * G.H - 0.5f) * Spacing.Y,
            (Hi.Z * G.D - 0.5f) * Spacing.Z};
        // Reject rays that could silently truncate the visible volume at the step limit.
        const double X = double(G.W) * Spacing.X * (Hi.X - Lo.X);
        const double Y = double(G.H) * Spacing.Y * (Hi.Y - Lo.Y);
        const double Z = double(G.D) * Spacing.Z * (Hi.Z - Lo.Z);
        const double Limit = double(CTMultiVolumeMaxRaySteps) * S.StepMm;
        return ctmultivolume_finite(Frame.MinMm) && ctmultivolume_finite(Frame.MaxMm) && S.StepMm > 0.f &&
            X * X + Y * Y + Z * Z <= Limit * Limit;
    }

    static __device__ inline CTMultiVolumeVector ctmultivolume_inverse_spacing(CTMultiVolumeVector S)
    {
        return {1.f / S.X, 1.f / S.Y, 1.f / S.Z};
    }

    // Extend the nearest center across the half-voxel margin at each face.
    static __device__ inline CTMultiVolumeVector ctmultivolume_to_index(const CTMultiVolumeGrid& G, CTMultiVolumeVector Pmm)
    {
        return {Pmm.X * G.InverseSpacing.X, Pmm.Y * G.InverseSpacing.Y, Pmm.Z * G.InverseSpacing.Z};
    }

    static __device__ inline CTMultiVolumeVector ctmultivolume_clamp_index(const CTMultiVolumeGrid& G, CTMultiVolumeVector Q)
    {
        return {fminf(fmaxf(Q.X, 0.f), float(G.W - 1)), fminf(fmaxf(Q.Y, 0.f), float(G.H - 1)),
            fminf(fmaxf(Q.Z, 0.f), float(G.D - 1))};
    }

    static __device__ inline float ctmultivolume_blend(float A, float B, float T)
    {
        return T == 0.f ? A : fmaf(T, B - A, A);
    }

    static __device__ inline float ctmultivolume_sample_index(const CTMultiVolumeGrid& G, CTMultiVolumeVector Q, bool Nearest)
    {
        const auto I = ctmultivolume_clamp_index(G, Q);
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
        const float A = ctmultivolume_blend(ctmultivolume_blend(V[0], V[Dx], Tx), ctmultivolume_blend(V[Dy], V[Dy + Dx], Tx), Ty);
        V += Dz;
        const float B = ctmultivolume_blend(ctmultivolume_blend(V[0], V[Dx], Tx), ctmultivolume_blend(V[Dy], V[Dy + Dx], Tx), Ty);
        return ctmultivolume_blend(A, B, I.Z - Z);
    }

    static __device__ inline float ctmultivolume_sample(const CTMultiVolumeGrid& G, CTMultiVolumeVector Pmm, bool Nearest)
    {
        return ctmultivolume_sample_index(G, ctmultivolume_to_index(G, Pmm), Nearest);
    }

    // Use one-sided differences at the boundary and zero for singleton axes.
    static __device__ inline float ctmultivolume_derivative(const CTMultiVolumeGrid& G, CTMultiVolumeVector I, CTMultiVolumeVector Axis,
        float T, int Size, float InverseSpacing, bool Nearest)
    {
        if (Size == 1)
            return 0.f;
        const float L = fminf(T, 1.f);
        const float R = fminf(float(Size - 1) - T, 1.f);
        const float A = ctmultivolume_sample_index(G, {I.X - L * Axis.X, I.Y - L * Axis.Y, I.Z - L * Axis.Z}, Nearest);
        const float B = ctmultivolume_sample_index(G, {I.X + R * Axis.X, I.Y + R * Axis.Y, I.Z + R * Axis.Z}, Nearest);
        return (B - A) * (InverseSpacing / (L + R));
    }

    static __device__ inline CTMultiVolumeVector ctmultivolume_gradient_index(const CTMultiVolumeGrid& G, CTMultiVolumeVector I, bool Nearest)
    {
        return {ctmultivolume_derivative(G, I, {1, 0, 0}, I.X, G.W, G.InverseSpacing.X, Nearest),
                ctmultivolume_derivative(G, I, {0, 1, 0}, I.Y, G.H, G.InverseSpacing.Y, Nearest),
                ctmultivolume_derivative(G, I, {0, 0, 1}, I.Z, G.D, G.InverseSpacing.Z, Nearest)};
    }

    static __device__ inline CTMultiVolumeVector ctmultivolume_gradient(const CTMultiVolumeGrid& G, CTMultiVolumeVector Pmm, bool Nearest)
    {
        auto I = ctmultivolume_clamp_index(G, ctmultivolume_to_index(G, Pmm));
        if (Nearest)
            I = {floorf(I.X + 0.5f), floorf(I.Y + 0.5f), floorf(I.Z + 0.5f)};
        return ctmultivolume_gradient_index(G, I, Nearest);
    }

    static __device__ inline float ctmultivolume_dot(CTMultiVolumeVector A, CTMultiVolumeVector B)
    {
        return A.X * B.X + A.Y * B.Y + A.Z * B.Z;
    }

    // Intersect with each half-space. Reject parallel rays only when outside.
    static __device__ inline bool ctmultivolume_clip_ray(const CTMultiVolumeSpatialSettings& S, CTMultiVolumeVector OriginMm,
        CTMultiVolumeVector Dir, float& Near, float& Far)
    {
        for (int I = 0; I < S.PlaneCount; ++I)
        {
            const auto& Plane = S.Planes[I];
            const float Slope = ctmultivolume_dot(Plane.Normal, Dir);
            const float Required = Plane.OffsetMm - ctmultivolume_dot(Plane.Normal, OriginMm);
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
    static __device__ inline float ctmultivolume_jitter(unsigned int Pixel, unsigned int Seed)
    {
        unsigned int Hash = Pixel + 0x9e3779b9u * (Seed + 1u);
        Hash = (Hash ^ (Hash >> 16)) * 0x7feb352du;
        Hash = (Hash ^ (Hash >> 15)) * 0x846ca68bu;
        Hash ^= Hash >> 16;
        return float(Hash >> 8) * (1.f / 16777216.f);
    }

    static __device__ inline float ctmultivolume_gradient_opacity(const CTMultiVolumeGradientOpacityPoint* Points, int Count, float3 Gradient)
    {
        if (!Count)
            return 1.f;
        const float M = norm3df(Gradient.x, Gradient.y, Gradient.z);
        if (!isfinite(M))
            return 0.f;
        if (M <= Points[0].Magnitude)
            return Points[0].Opacity;
        for (int I = 1; I < Count; ++I)
        {
            const CTMultiVolumeGradientOpacityPoint& A = Points[I - 1];
            const CTMultiVolumeGradientOpacityPoint& B = Points[I];
            if (M <= B.Magnitude)
                return fmaf((M - A.Magnitude) / (B.Magnitude - A.Magnitude), B.Opacity - A.Opacity, A.Opacity);
        }
        return Points[Count - 1].Opacity;
    }

    static __device__ inline float ctmultivolume_gradient_opacity_for_settings(const CTMultiVolumeLightingSettings& S, float3 Gradient)
    {
        return ctmultivolume_gradient_opacity(S.GradientOpacity, S.GradientOpacityCount, Gradient);
    }

    static __device__ inline float ctmultivolume_light_dot(float3 A, float3 B)
    {
        return A.x * B.x + A.y * B.y + A.z * B.z;
    }

    static __device__ inline float3 ctmultivolume_unit_vector(float3 V)
    {
        const float Length2 = ctmultivolume_light_dot(V, V);
        if (!(Length2 > 0.f && isfinite(Length2)))
            return make_float3(0.f, 0.f, 0.f);
        const float Inv = rsqrtf(Length2);
        return make_float3(V.x * Inv, V.y * Inv, V.z * Inv);
    }

    // Two-sided Blinn-Phong returns a color multiplier and additive white highlight.
    static __device__ inline float2 ctmultivolume_material(const CTMultiVolumeLightingSettings& S, float3 Gradient, float3 RayDir,
        const float* LightDirection = nullptr)
    {
        const float3 V = ctmultivolume_unit_vector(make_float3(-RayDir.x, -RayDir.y, -RayDir.z));
        float3 N = ctmultivolume_unit_vector(Gradient);
        if (ctmultivolume_light_dot(N, V) < 0.f)
            N = make_float3(-N.x, -N.y, -N.z);
        const float* D = LightDirection ? LightDirection : S.LightDirection;
        const float3 Light = make_float3(D[0], D[1], D[2]);
        const float3 L = ctmultivolume_light_dot(Light, Light) > 0.f ? ctmultivolume_unit_vector(Light) : V;
        const float Cosine = __saturatef(ctmultivolume_light_dot(N, L));
        if (Cosine == 0.f)
            return make_float2(S.Ambient, 0.f);
        const float3 H = ctmultivolume_unit_vector(make_float3(V.x + L.x, V.y + L.y, V.z + L.z));
        const float Highlight = S.Specular * powf(__saturatef(ctmultivolume_light_dot(N, H)), S.SpecularPower);
        return make_float2(fmaf(S.Diffuse, Cosine, S.Ambient), Highlight);
    }

    static __device__ inline float3 ctmultivolume_shade(float3 Color, float2 material_params)
    {
        return make_float3(__saturatef(fmaf(Color.x, material_params.x, material_params.y)),
                           __saturatef(fmaf(Color.y, material_params.x, material_params.y)),
                           __saturatef(fmaf(Color.z, material_params.x, material_params.y)));
    }

    static __device__ inline bool ctmultivolume_intersect_axis(float O, float D, float Lo, float Hi, float& Near, float& Far)
    {
        if (D == 0.f)
            return O >= Lo && O <= Hi;
        const float T0 = (Lo - O) / D;
        const float T1 = (Hi - O) / D;
        Near = fmaxf(Near, fminf(T0, T1));
        Far = fminf(Far, fmaxf(T0, T1));
        return Near < Far;
    }

    static __device__ inline bool ctmultivolume_make_ray(const CTMultiVolumeFrame& Frame, float U, float V,
        CTMultiVolumeVector& O, CTMultiVolumeVector& D)
    {
        const auto& S = Frame.Settings;
        O = S.EyeMm;
        D = S.ForwardMm;
        CTMultiVolumeVector& Shift = S.Orthographic ? O : D;
        Shift.X += U * S.SpanXmm.X + V * S.SpanYmm.X;
        Shift.Y += U * S.SpanXmm.Y + V * S.SpanYmm.Y;
        Shift.Z += U * S.SpanXmm.Z + V * S.SpanYmm.Z;
        const float Inv = rsqrtf(ctmultivolume_dot(D, D));
        if (!isfinite(Inv) || Inv <= 0.f)
            return false;
        D = {D.X * Inv, D.Y * Inv, D.Z * Inv};
        return true;
    }

    static __device__ inline bool ctmultivolume_intersect_box(const CTMultiVolumeFrame& Frame, CTMultiVolumeVector O, CTMultiVolumeVector D,
        float MinZ, float MaxZ, float& Near, float& Far)
    {
        return MinZ < MaxZ && ctmultivolume_intersect_axis(O.X, D.X, Frame.MinMm.X, Frame.MaxMm.X, Near, Far) &&
            ctmultivolume_intersect_axis(O.Y, D.Y, Frame.MinMm.Y, Frame.MaxMm.Y, Near, Far) &&
            ctmultivolume_intersect_axis(O.Z, D.Z, MinZ, MaxZ, Near, Far) &&
            ctmultivolume_clip_ray(Frame.Settings.Spatial, O, D, Near, Far);
    }

    static __device__ inline float4 ctmultivolume_lookup_rgba(const CTMultiVolumeInput& V, float HU)
    {
        const float Index = __saturatef((HU - V.MinHU) * V.InvRange) * V.Last;
        const int K = min(int(Index), V.Last - 1);
        const float T = Index - K;
        const float4* Table = reinterpret_cast<const float4*>(V.Table);
        const float4 A = Table[K], B = Table[K + 1];
        return make_float4(ctmultivolume_blend(A.x, B.x, T), ctmultivolume_blend(A.y, B.y, T), ctmultivolume_blend(A.z, B.z, T),
            __saturatef(ctmultivolume_blend(A.w, B.w, T)));
    }

    // Classify, light and composite each sample without materializing extra volumes.
    static __device__ inline void ctmultivolume_accumulate(const CTMultiVolumeInput& V, const CTMultiVolumeSettings& S,
        CTMultiVolumeVector P, CTMultiVolumeVector D, float Delta, float OpacityScale, float4& Result)
    {
        const float HU = ctmultivolume_sample(V.Grid, P, S.Spatial.Nearest);
        if (!isfinite(HU))
            return;
        float4 Color = ctmultivolume_lookup_rgba(V, HU);
        float Alpha = __saturatef(Color.w * OpacityScale);
        if (Alpha == 0.f)
            return;

        const auto& L = S.Lighting;
        if (L.Shade || L.GradientOpacityCount > 0)
        {
            const CTMultiVolumeVector Grad = ctmultivolume_gradient(V.Grid, P, S.Spatial.Nearest);
            const float3 G = make_float3(Grad.X, Grad.Y, Grad.Z);
            Alpha *= ctmultivolume_gradient_opacity_for_settings(L, G);
            if (L.Shade)
            {
                const float2 Material = ctmultivolume_material(L, G, make_float3(D.X, D.Y, D.Z));
                const float3 Lit = ctmultivolume_shade(make_float3(Color.x, Color.y, Color.z), Material);
                Color = make_float4(Lit.x, Lit.y, Lit.z, Alpha);
            }
        }
        const float Corrected = Alpha >= 1.f || Delta == S.OpacityReferenceMm
            ? Alpha : -expm1f(log1pf(-Alpha) * (Delta / S.OpacityReferenceMm));
        const float Weight = (1.f - Result.w) * Corrected;
        Result.x += Weight * Color.x;
        Result.y += Weight * Color.y;
        Result.z += Weight * Color.z;
        Result.w += Weight;
    }

    // A single thread in each block decodes the camera, sampling and clipping vector.
    static __device__ inline bool ctmultivolume_apply_ray_params(CTMultiVolumeFrame& Frame)
    {
        const float* p = Frame.Params;
        auto& S = Frame.Settings;
        if (!ctmultivolume_finite_params(p, Frame.ParamCount) || !ctmultivolume_valid_flag(p[12]) ||
            (p[3] == 0.f && p[4] == 0.f && p[5] == 0.f))
            return false;
        S.EyeMm = {p[0], p[1], p[2]};
        S.ForwardMm = {p[3], p[4], p[5]};
        S.SpanXmm = {p[6], p[7], p[8]};
        S.SpanYmm = {p[9], p[10], p[11]};
        S.Orthographic = p[12] != 0.f;
        if (Frame.ParamCount >= CTMultiVolumeFrameCount)
        {
            // Dynamic dimensions must agree with the statically allocated output.
            if (p[13] != S.Width || p[14] != S.Height || !(p[16] > 0.f && p[16] <= 1.f) ||
                !ctmultivolume_valid_flag(p[17]) || !ctmultivolume_valid_flag(p[18]) || p[19] < 0.f || p[19] >= 4294967296.f ||
                p[19] != truncf(p[19]) || !ctmultivolume_valid_flag(p[20]) || p[23] < 0.f)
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
            if (!ctmultivolume_valid_sampling(S.StepMm, S.Sampling))
                return false;
            if (Frame.ParamCount > CTMultiVolumeFrameCount && !ctmultivolume_set_clip(p + CTMultiVolumeFrameCount,
                Frame.ParamCount - CTMultiVolumeFrameCount, S.ClipMin, S.ClipMax, S.Spatial))
                return false;
        }
        return true;
    }

    // Both paths compute sampling distance, HU mapping and clipping on device.
    static __device__ inline bool ctmultivolume_prepare_rays(CTMultiVolumeFrame& Frame)
    {
        if (Frame.Params && !ctmultivolume_apply_ray_params(Frame))
            return false;
        Frame.Primary.Grid.InverseSpacing = ctmultivolume_inverse_spacing(Frame.Settings.SpacingMm);
        if (Frame.Primary.Table)
            Frame.Primary.InvRange = 1.f / (Frame.Primary.MaxHU - Frame.Primary.MinHU);
        if (Frame.Secondary.Table)
        {
            Frame.Secondary.Grid.InverseSpacing = Frame.Primary.Grid.InverseSpacing;
            Frame.Secondary.InvRange = 1.f / (Frame.Secondary.MaxHU - Frame.Secondary.MinHU);
        }
        return ctmultivolume_set_ray_bounds(Frame);
    }

    static __global__ void ctmultivolume_kernel(const __grid_constant__ CTMultiVolumeFrame Base)
    {
        __shared__ CTMultiVolumeSharedParams<CTMultiVolumeFrame> Shared;
        __shared__ bool Valid;
        if (threadIdx.x == 0 && threadIdx.y == 0)
            Valid = ctmultivolume_prepare_rays(Shared.init(Base));
        // Threads outside the image must participate in the block barrier.
        __syncthreads();
        const int X = blockIdx.x * blockDim.x + threadIdx.x;
        const int Y = blockIdx.y * blockDim.y + threadIdx.y;
        if (X >= Base.Settings.Width || Y >= Base.Settings.Height)
            return;
        const int Pixel = Y * Base.Settings.Width + X;
        if (!Valid || ctmultivolume_invalid_input(Base.Primary.Grid.Data) || ctmultivolume_invalid_input(Base.Primary.Table) ||
            ctmultivolume_invalid_input(Base.Secondary.Grid.Data) || ctmultivolume_invalid_input(Base.Secondary.Table))
        {
            const int Channels = 4;
            for (int c = 0; c < Channels; ++c)
                Base.Output[Pixel + c * Base.Stride] = ctmultivolume_invalid_value();
            return;
        }
        const CTMultiVolumeFrame& Frame = Shared.get();
        const auto& S = Frame.Settings;
        float4 Result = make_float4(0.f, 0.f, 0.f, 0.f);
        CTMultiVolumeVector O, D;
        float Near = 0.f, Far = FLT_MAX;
        if (ctmultivolume_make_ray(Frame, (X + 0.5f) / S.Width - 0.5f, (Y + 0.5f) / S.Height - 0.5f, O, D) &&
            ctmultivolume_intersect_box(Frame, O, D, Frame.MinMm.Z, Frame.MaxMm.Z, Near, Far))
        {
            const float Phase = S.Lighting.Jitter ? ctmultivolume_jitter(Pixel, S.Lighting.Seed) : 0.5f;
            const float Length = Far - Near;
            for (int I = 0; I < CTMultiVolumeMaxRaySteps; ++I)
            {
                const float Start = I * S.StepMm;
                if (Start >= Length)
                    break;
                const float Delta = fminf(S.StepMm, Length - Start);
                const float T = Near + (Start + Phase * Delta);
                const CTMultiVolumeVector P{fmaf(D.X, T, O.X), fmaf(D.Y, T, O.Y), fmaf(D.Z, T, O.Z)};
                ctmultivolume_accumulate(Frame.Primary, S, P, D, Delta, 1.f, Result);
                ctmultivolume_accumulate(Frame.Secondary, S, P, D, Delta, S.SecondOpacityScale, Result);
                if (Result.w >= S.StopOpacity)
                    break;
            }
        }
        Frame.Output[Pixel] = Result.x;
        Frame.Output[Pixel + Frame.Stride] = Result.y;
        Frame.Output[Pixel + 2 * Frame.Stride] = Result.z;
        Frame.Output[Pixel + 3 * Frame.Stride] = Result.w;
    }

    int ctmultivolume_cuda(const CTMultiVolumeFrame& frame, CudaCompute& cmd, const Option& /*opt*/)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTMultiVolume forward failed  get_stream returned %d", ret);
            return ret;
        }

        const dim3 threads_per_block(16, 16);
        const dim3 blocks_per_grid((frame.Settings.Width + 15) / 16, (frame.Settings.Height + 15) / 16);
        ctmultivolume_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(frame);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTMultiVolume forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -2;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
