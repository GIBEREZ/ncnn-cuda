// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctvolumerender_cuda.h"

#if NCNN_CUDA

#include "command.h"
#include <cuda_runtime.h>
#include <cfloat>
#include <new>
#include <type_traits>

namespace ncnn {

    static __device__ inline bool ctvolumerender_spatial_finite(float value)
    {
        return isfinite(value);
    }

    static __device__ inline bool ctvolumerender_finite(CTVolumeRenderVector V)
    {
        return ctvolumerender_spatial_finite(V.X) && ctvolumerender_spatial_finite(V.Y) && ctvolumerender_spatial_finite(V.Z);
    }

    static __device__ inline bool ctvolumerender_valid_planes(const CTVolumeRenderSpatialSettings& S)
    {
        if (S.PlaneCount < 0 || S.PlaneCount > int(sizeof(S.Planes) / sizeof(S.Planes[0])))
            return false;
        for (int I = 0; I < S.PlaneCount; ++I)
        {
            const auto& N = S.Planes[I].Normal;
            if (!ctvolumerender_finite(N) || (N.X == 0.f && N.Y == 0.f && N.Z == 0.f) || !ctvolumerender_spatial_finite(S.Planes[I].OffsetMm))
                return false;
        }
        return true;
    }

    // Six box bounds followed by zero or more groups of plane normal XYZ and offset in mm.
    static __device__ inline bool ctvolumerender_set_clip(const float* values, int count, CTVolumeRenderVector& lo, CTVolumeRenderVector& hi,
        CTVolumeRenderSpatialSettings& settings)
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
        return ctvolumerender_valid_planes(settings);
    }

    // Reserve a quiet NaN payload for invalid parameters in all output elements.
    // Downstream CT layers can check the first element without rejecting ordinary NaNs.
    static constexpr unsigned int CTVolumeRenderParamErrorBits = 0x7fc04354u;

    static __device__ inline float ctvolumerender_invalid_value()
    {
        return __uint_as_float(CTVolumeRenderParamErrorBits);
    }

    static __device__ inline bool ctvolumerender_invalid_input(const float* data)
    {
        return data && __float_as_uint(data[0]) == CTVolumeRenderParamErrorBits;
    }

    static __device__ inline bool ctvolumerender_valid_flag(float value)
    {
        return value == 0.f || value == 1.f;
    }

    static __device__ inline bool ctvolumerender_finite_params(const float* values, int count)
    {
        for (int i = 0; i < count; ++i)
            if (!isfinite(values[i]))
                return false;
        return true;
    }

    // Parameter structs have default member initializers. Construct one shared copy
    // per block before applying dynamic overrides and synchronizing the readers.
    template<class T>
    struct CTVolumeRenderSharedParams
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

    static __device__ inline bool ctvolumerender_valid_sampling(float Step, const CTVolumeRenderSamplingSettings& S)
    {
        return (S.Quality == CTVolumeRenderQuality::Normal || S.Quality == CTVolumeRenderQuality::Adaptive ||
                S.Quality == CTVolumeRenderQuality::Maximum) &&
            Step > 0.f && isfinite(Step) && isfinite(1.f / Step) &&
            S.TargetFPS > 0.f && isfinite(S.TargetFPS) &&
            S.MaxStepScale >= 1.f && isfinite(S.MaxStepScale * Step) &&
            S.LastFrameMs >= 0.f && isfinite(S.LastFrameMs) &&
            S.LastStepMm >= 0.f && isfinite(S.LastStepMm);
    }

    // Smooth frame feedback with a square root and restore the base step when idle.
    static __device__ inline float ctvolumerender_sampling_step_mm(float Base, const CTVolumeRenderSamplingSettings& S)
    {
        if (S.Quality == CTVolumeRenderQuality::Maximum)
            return 0.5f * Base;
        if (S.Quality != CTVolumeRenderQuality::Adaptive || !S.Interacting || S.LastFrameMs == 0.f)
            return Base;
        const float Previous = S.LastStepMm > 0.f ? S.LastStepMm : Base;
        const float Ratio = S.LastFrameMs * (S.TargetFPS / 1000.f);
        return fminf(Base * S.MaxStepScale, fmaxf(Base, Previous * sqrtf(Ratio)));
    }

    static constexpr int CTVolumeRenderMaxRaySteps = 16384;

    static constexpr int CTVolumeRenderFrameCount = 24;

    // CTVolumeRender appends a zero-based slice index (-1 disables) and extraction progress.
    static constexpr int CTVolumeRenderDisplayCount = CTVolumeRenderFrameCount + 2;

    // Clip relative to voxel boundaries and use the same step limit for both paths.
    static __device__ inline bool ctvolumerender_set_ray_bounds(CTVolumeRenderFrame& Frame)
    {
        auto& S = Frame.Settings;
        const auto& G = Frame.Primary.Grid;
        const auto Spacing = S.SpacingMm;
        const auto Lo = S.ClipMin;
        const auto Hi = S.ClipMax;
        S.StepMm = ctvolumerender_sampling_step_mm(S.StepMm, S.Sampling);
        Frame.MinMm = {(Lo.X * G.W - 0.5f) * Spacing.X, (Lo.Y * G.H - 0.5f) * Spacing.Y,
            (Lo.Z * G.D - 0.5f) * Spacing.Z};
        Frame.MaxMm = {(Hi.X * G.W - 0.5f) * Spacing.X, (Hi.Y * G.H - 0.5f) * Spacing.Y,
            (Hi.Z * G.D - 0.5f) * Spacing.Z};
        // Reject rays that could silently truncate the visible volume at the step limit.
        const double X = double(G.W) * Spacing.X * (Hi.X - Lo.X);
        const double Y = double(G.H) * Spacing.Y * (Hi.Y - Lo.Y);
        const double Z = double(G.D) * Spacing.Z * (Hi.Z - Lo.Z);
        const double Limit = double(CTVolumeRenderMaxRaySteps) * S.StepMm;
        return ctvolumerender_finite(Frame.MinMm) && ctvolumerender_finite(Frame.MaxMm) && S.StepMm > 0.f &&
            X * X + Y * Y + Z * Z <= Limit * Limit;
    }

    static constexpr int CTVolumeRenderBrickSize = 8;

    static __host__ __device__ inline int ctvolumerender_brick_count(int N)
    {
        return (N - 1) / CTVolumeRenderBrickSize + 1;
    }

    static __device__ inline CTVolumeRenderVector ctvolumerender_inverse_spacing(CTVolumeRenderVector S)
    {
        return {1.f / S.X, 1.f / S.Y, 1.f / S.Z};
    }

    // Extend the nearest center across the half-voxel margin at each face.
    static __device__ inline CTVolumeRenderVector ctvolumerender_to_index(const CTVolumeRenderGrid& G, CTVolumeRenderVector Pmm)
    {
        return {Pmm.X * G.InverseSpacing.X, Pmm.Y * G.InverseSpacing.Y, Pmm.Z * G.InverseSpacing.Z};
    }

    static __device__ inline CTVolumeRenderVector ctvolumerender_clamp_index(const CTVolumeRenderGrid& G, CTVolumeRenderVector Q)
    {
        return {fminf(fmaxf(Q.X, 0.f), float(G.W - 1)), fminf(fmaxf(Q.Y, 0.f), float(G.H - 1)),
            fminf(fmaxf(Q.Z, 0.f), float(G.D - 1))};
    }

    static __device__ inline float ctvolumerender_blend(float A, float B, float T)
    {
        return T == 0.f ? A : fmaf(T, B - A, A);
    }

    static __device__ inline float ctvolumerender_sample_index(const CTVolumeRenderGrid& G, CTVolumeRenderVector Q, bool Nearest)
    {
        const auto I = ctvolumerender_clamp_index(G, Q);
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
        const float A = ctvolumerender_blend(ctvolumerender_blend(V[0], V[Dx], Tx), ctvolumerender_blend(V[Dy], V[Dy + Dx], Tx), Ty);
        V += Dz;
        const float B = ctvolumerender_blend(ctvolumerender_blend(V[0], V[Dx], Tx), ctvolumerender_blend(V[Dy], V[Dy + Dx], Tx), Ty);
        return ctvolumerender_blend(A, B, I.Z - Z);
    }

    static __device__ inline float ctvolumerender_sample(const CTVolumeRenderGrid& G, CTVolumeRenderVector Pmm, bool Nearest)
    {
        return ctvolumerender_sample_index(G, ctvolumerender_to_index(G, Pmm), Nearest);
    }

    // Use one-sided differences at the boundary and zero for singleton axes.
    static __device__ inline float ctvolumerender_derivative(const CTVolumeRenderGrid& G, CTVolumeRenderVector I, CTVolumeRenderVector Axis,
        float T, int Size, float InverseSpacing, bool Nearest)
    {
        if (Size == 1)
            return 0.f;
        const float L = fminf(T, 1.f);
        const float R = fminf(float(Size - 1) - T, 1.f);
        const float A = ctvolumerender_sample_index(G, {I.X - L * Axis.X, I.Y - L * Axis.Y, I.Z - L * Axis.Z}, Nearest);
        const float B = ctvolumerender_sample_index(G, {I.X + R * Axis.X, I.Y + R * Axis.Y, I.Z + R * Axis.Z}, Nearest);
        return (B - A) * (InverseSpacing / (L + R));
    }

    static __device__ inline CTVolumeRenderVector ctvolumerender_gradient_index(const CTVolumeRenderGrid& G, CTVolumeRenderVector I, bool Nearest)
    {
        return {ctvolumerender_derivative(G, I, {1, 0, 0}, I.X, G.W, G.InverseSpacing.X, Nearest),
                ctvolumerender_derivative(G, I, {0, 1, 0}, I.Y, G.H, G.InverseSpacing.Y, Nearest),
                ctvolumerender_derivative(G, I, {0, 0, 1}, I.Z, G.D, G.InverseSpacing.Z, Nearest)};
    }

    static __device__ inline CTVolumeRenderVector ctvolumerender_gradient(const CTVolumeRenderGrid& G, CTVolumeRenderVector Pmm, bool Nearest)
    {
        auto I = ctvolumerender_clamp_index(G, ctvolumerender_to_index(G, Pmm));
        if (Nearest)
            I = {floorf(I.X + 0.5f), floorf(I.Y + 0.5f), floorf(I.Z + 0.5f)};
        return ctvolumerender_gradient_index(G, I, Nearest);
    }

    static __device__ inline float ctvolumerender_dot(CTVolumeRenderVector A, CTVolumeRenderVector B)
    {
        return A.X * B.X + A.Y * B.Y + A.Z * B.Z;
    }

    // Intersect with each half-space. Reject parallel rays only when outside.
    static __device__ inline bool ctvolumerender_clip_ray(const CTVolumeRenderSpatialSettings& S, CTVolumeRenderVector OriginMm,
        CTVolumeRenderVector Dir, float& Near, float& Far)
    {
        for (int I = 0; I < S.PlaneCount; ++I)
        {
            const auto& Plane = S.Planes[I];
            const float Slope = ctvolumerender_dot(Plane.Normal, Dir);
            const float Required = Plane.OffsetMm - ctvolumerender_dot(Plane.Normal, OriginMm);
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
    static __device__ inline float ctvolumerender_jitter(unsigned int Pixel, unsigned int Seed)
    {
        unsigned int Hash = Pixel + 0x9e3779b9u * (Seed + 1u);
        Hash = (Hash ^ (Hash >> 16)) * 0x7feb352du;
        Hash = (Hash ^ (Hash >> 15)) * 0x846ca68bu;
        Hash ^= Hash >> 16;
        return float(Hash >> 8) * (1.f / 16777216.f);
    }

    static __device__ inline float ctvolumerender_gradient_opacity(const CTVolumeRenderGradientOpacityPoint* Points, int Count, float3 Gradient)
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
            const CTVolumeRenderGradientOpacityPoint& A = Points[I - 1];
            const CTVolumeRenderGradientOpacityPoint& B = Points[I];
            if (M <= B.Magnitude)
                return fmaf((M - A.Magnitude) / (B.Magnitude - A.Magnitude), B.Opacity - A.Opacity, A.Opacity);
        }
        return Points[Count - 1].Opacity;
    }

    static __device__ inline float ctvolumerender_gradient_opacity_for_settings(const CTVolumeRenderLightingSettings& S, float3 Gradient)
    {
        return ctvolumerender_gradient_opacity(S.GradientOpacity, S.GradientOpacityCount, Gradient);
    }

    static __device__ inline float ctvolumerender_light_dot(float3 A, float3 B)
    {
        return A.x * B.x + A.y * B.y + A.z * B.z;
    }

    static __device__ inline float3 ctvolumerender_unit_vector(float3 V)
    {
        const float Length2 = ctvolumerender_light_dot(V, V);
        if (!(Length2 > 0.f && isfinite(Length2)))
            return make_float3(0.f, 0.f, 0.f);
        const float Inv = rsqrtf(Length2);
        return make_float3(V.x * Inv, V.y * Inv, V.z * Inv);
    }

    // Two-sided Blinn-Phong returns a color multiplier and additive white highlight.
    static __device__ inline float2 ctvolumerender_material(const CTVolumeRenderLightingSettings& S, float3 Gradient, float3 RayDir,
        const float* LightDirection = nullptr)
    {
        const float3 V = ctvolumerender_unit_vector(make_float3(-RayDir.x, -RayDir.y, -RayDir.z));
        float3 N = ctvolumerender_unit_vector(Gradient);
        if (ctvolumerender_light_dot(N, V) < 0.f)
            N = make_float3(-N.x, -N.y, -N.z);
        const float* D = LightDirection ? LightDirection : S.LightDirection;
        const float3 Light = make_float3(D[0], D[1], D[2]);
        const float3 L = ctvolumerender_light_dot(Light, Light) > 0.f ? ctvolumerender_unit_vector(Light) : V;
        const float Cosine = __saturatef(ctvolumerender_light_dot(N, L));
        if (Cosine == 0.f)
            return make_float2(S.Ambient, 0.f);
        const float3 H = ctvolumerender_unit_vector(make_float3(V.x + L.x, V.y + L.y, V.z + L.z));
        const float Highlight = S.Specular * powf(__saturatef(ctvolumerender_light_dot(N, H)), S.SpecularPower);
        return make_float2(fmaf(S.Diffuse, Cosine, S.Ambient), Highlight);
    }

    static __device__ inline float3 ctvolumerender_shade(float3 Color, float2 material_params)
    {
        return make_float3(__saturatef(fmaf(Color.x, material_params.x, material_params.y)),
                           __saturatef(fmaf(Color.y, material_params.x, material_params.y)),
                           __saturatef(fmaf(Color.z, material_params.x, material_params.y)));
    }

    static __device__ inline bool ctvolumerender_intersect_axis(float O, float D, float Lo, float Hi, float& Near, float& Far)
    {
        if (D == 0.f)
            return O >= Lo && O <= Hi;
        const float T0 = (Lo - O) / D;
        const float T1 = (Hi - O) / D;
        Near = fmaxf(Near, fminf(T0, T1));
        Far = fminf(Far, fmaxf(T0, T1));
        return Near < Far;
    }

    static __device__ inline bool ctvolumerender_make_ray(const CTVolumeRenderFrame& Frame, float U, float V,
        CTVolumeRenderVector& O, CTVolumeRenderVector& D)
    {
        const auto& S = Frame.Settings;
        O = S.EyeMm;
        D = S.ForwardMm;
        CTVolumeRenderVector& Shift = S.Orthographic ? O : D;
        Shift.X += U * S.SpanXmm.X + V * S.SpanYmm.X;
        Shift.Y += U * S.SpanXmm.Y + V * S.SpanYmm.Y;
        Shift.Z += U * S.SpanXmm.Z + V * S.SpanYmm.Z;
        const float Inv = rsqrtf(ctvolumerender_dot(D, D));
        if (!isfinite(Inv) || Inv <= 0.f)
            return false;
        D = {D.X * Inv, D.Y * Inv, D.Z * Inv};
        return true;
    }

    static __device__ inline bool ctvolumerender_intersect_box(const CTVolumeRenderFrame& Frame, CTVolumeRenderVector O, CTVolumeRenderVector D,
        float MinZ, float MaxZ, float& Near, float& Far)
    {
        return MinZ < MaxZ && ctvolumerender_intersect_axis(O.X, D.X, Frame.MinMm.X, Frame.MaxMm.X, Near, Far) &&
            ctvolumerender_intersect_axis(O.Y, D.Y, Frame.MinMm.Y, Frame.MaxMm.Y, Near, Far) &&
            ctvolumerender_intersect_axis(O.Z, D.Z, MinZ, MaxZ, Near, Far) &&
            ctvolumerender_clip_ray(Frame.Settings.Spatial, O, D, Near, Far);
    }

    static __device__ inline float4 ctvolumerender_lookup_rgba(const CTVolumeRenderInput& V, float HU)
    {
        const float Index = __saturatef((HU - V.MinHU) * V.InvRange) * V.Last;
        const int K = min(int(Index), V.Last - 1);
        const float T = Index - K;
        const float4* Table = reinterpret_cast<const float4*>(V.Table);
        const float4 A = Table[K], B = Table[K + 1];
        return make_float4(ctvolumerender_blend(A.x, B.x, T), ctvolumerender_blend(A.y, B.y, T), ctvolumerender_blend(A.z, B.z, T),
            __saturatef(ctvolumerender_blend(A.w, B.w, T)));
    }

    // Classify, light and composite each sample without materializing extra volumes.
    static __device__ inline void ctvolumerender_accumulate(const CTVolumeRenderInput& V, const CTVolumeRenderSettings& S,
        CTVolumeRenderVector P, CTVolumeRenderVector D, float Delta, float OpacityScale, float4& Result)
    {
        const float HU = ctvolumerender_sample(V.Grid, P, S.Spatial.Nearest);
        if (!isfinite(HU))
            return;
        float4 Color = ctvolumerender_lookup_rgba(V, HU);
        float Alpha = __saturatef(Color.w * OpacityScale);
        if (Alpha == 0.f)
            return;

        const auto& L = S.Lighting;
        if (L.Shade || L.GradientOpacityCount > 0)
        {
            const CTVolumeRenderVector Grad = ctvolumerender_gradient(V.Grid, P, S.Spatial.Nearest);
            const float3 G = make_float3(Grad.X, Grad.Y, Grad.Z);
            Alpha *= ctvolumerender_gradient_opacity_for_settings(L, G);
            if (L.Shade)
            {
                const float2 Material = ctvolumerender_material(L, G, make_float3(D.X, D.Y, D.Z));
                const float3 Lit = ctvolumerender_shade(make_float3(Color.x, Color.y, Color.z), Material);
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

    static __device__ inline float ctvolumerender_brick_exit_distance(int Brick, float P, float D, float Spacing)
    {
        if (D == 0.f)
            return FLT_MAX;
        const int Boundary = (Brick + (D > 0.f ? 1 : 0)) * CTVolumeRenderBrickSize;
        return ((float(Boundary) - 0.5f) * Spacing - P) / D;
    }

    // Keep the original phase and leave one step for the short boundary segment.
    static __device__ inline int ctvolumerender_skip_steps(const CTVolumeRenderFrame& Frame, CTVolumeRenderVector P, CTVolumeRenderVector D)
    {
        const auto& G = Frame.Primary.Grid;
        const CTVolumeRenderVector I = ctvolumerender_clamp_index(G, ctvolumerender_to_index(G, P));
        const int X = min(int(I.X + 0.5f) / CTVolumeRenderBrickSize, ctvolumerender_brick_count(G.W) - 1);
        const int Y = min(int(I.Y + 0.5f) / CTVolumeRenderBrickSize, ctvolumerender_brick_count(G.H) - 1);
        const int Z = min(int(I.Z + 0.5f) / CTVolumeRenderBrickSize, ctvolumerender_brick_count(G.D) - 1);
        if (Frame.Occupancy[(Z * ctvolumerender_brick_count(G.H) + Y) * ctvolumerender_brick_count(G.W) + X] != 0.f)
            return 0;

        const CTVolumeRenderVector S = Frame.Settings.SpacingMm;
        const float Distance = fminf(ctvolumerender_brick_exit_distance(X, P.X, D.X, S.X),
            fminf(ctvolumerender_brick_exit_distance(Y, P.Y, D.Y, S.Y), ctvolumerender_brick_exit_distance(Z, P.Z, D.Z, S.Z)));
        return max(1, int(fminf(float(CTVolumeRenderMaxRaySteps), fmaxf(0.f, Distance / Frame.Settings.StepMm))) - 1);
    }

    // A single thread in each block decodes the camera, sampling and clipping vector.
    static __device__ inline bool ctvolumerender_apply_ray_params(CTVolumeRenderFrame& Frame)
    {
        const float* p = Frame.Params;
        auto& S = Frame.Settings;
        if (!ctvolumerender_finite_params(p, Frame.ParamCount) || !ctvolumerender_valid_flag(p[12]) ||
            (p[3] == 0.f && p[4] == 0.f && p[5] == 0.f))
            return false;
        S.EyeMm = {p[0], p[1], p[2]};
        S.ForwardMm = {p[3], p[4], p[5]};
        S.SpanXmm = {p[6], p[7], p[8]};
        S.SpanYmm = {p[9], p[10], p[11]};
        S.Orthographic = p[12] != 0.f;
        if (Frame.ParamCount >= CTVolumeRenderFrameCount)
        {
            // Dynamic dimensions must agree with the statically allocated output.
            if (p[13] != S.Width || p[14] != S.Height || !(p[16] > 0.f && p[16] <= 1.f) ||
                !ctvolumerender_valid_flag(p[17]) || !ctvolumerender_valid_flag(p[18]) || p[19] < 0.f || p[19] >= 4294967296.f ||
                p[19] != truncf(p[19]) || !ctvolumerender_valid_flag(p[20]) || p[23] < 0.f)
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
            if (!ctvolumerender_valid_sampling(S.StepMm, S.Sampling))
                return false;
            if (Frame.ParamCount == CTVolumeRenderDisplayCount)
            {
                if (p[24] != truncf(p[24]) || p[24] < -1.f || p[24] >= Frame.Primary.Grid.D ||
                    p[25] < 0.f || p[25] > 1.f || (p[24] < 0.f && p[25] != 0.f))
                    return false;
                Frame.SelectedSlice = static_cast<int>(p[24]);
                Frame.Extraction = p[25];
            }
            else if (Frame.ParamCount > CTVolumeRenderFrameCount && !ctvolumerender_set_clip(p + CTVolumeRenderFrameCount,
                Frame.ParamCount - CTVolumeRenderFrameCount, S.ClipMin, S.ClipMax, S.Spatial))
                return false;
        }
        return true;
    }

    // Both paths compute sampling distance, HU mapping and clipping on device.
    static __device__ inline bool ctvolumerender_prepare_rays(CTVolumeRenderFrame& Frame)
    {
        if (Frame.Params && !ctvolumerender_apply_ray_params(Frame))
            return false;
        Frame.Primary.Grid.InverseSpacing = ctvolumerender_inverse_spacing(Frame.Settings.SpacingMm);
        if (Frame.Primary.Table)
            Frame.Primary.InvRange = 1.f / (Frame.Primary.MaxHU - Frame.Primary.MinHU);
        return ctvolumerender_set_ray_bounds(Frame);
    }

    // Map the lower volume, selected slice and upper volume back to the original grid.
    static __device__ inline bool ctvolumerender_slice_interval(const CTVolumeRenderFrame& Frame, int Side, CTVolumeRenderVector& O,
        CTVolumeRenderVector D, float& Near, float& Far, float4& Result, float& Depth)
    {
        const auto& G = Frame.Primary.Grid;
        const auto& S = Frame.Settings;
        const float CenterZ = Frame.SelectedSlice * S.SpacingMm.Z;
        const float HalfLayer = 0.5f * S.SpacingMm.Z;
        const float ShortSide = fminf(G.W * S.SpacingMm.X, G.H * S.SpacingMm.Y);
        // Keep a narrow rim visible from the side. Sample only the selected slice.
        const float HalfSheet = fmaxf(HalfLayer, 0.004f * ShortSide);
        if (Side != 0)
        {
            const float Spread = HalfSheet - HalfLayer + Frame.Extraction * 0.08f * G.D * S.SpacingMm.Z;
            O.Z -= Side * Spread;
            const float MinZ = Side > 0 ? fmaxf(CenterZ + HalfLayer, Frame.MinMm.Z) : Frame.MinMm.Z;
            const float MaxZ = Side < 0 ? fminf(CenterZ - HalfLayer, Frame.MaxMm.Z) : Frame.MaxMm.Z;
            return ctvolumerender_intersect_box(Frame, O, D, MinZ, MaxZ, Near, Far);
        }

        // Move within the axial plane towards the camera to preserve orientation.
        const float Length2 = ctvolumerender_dot(S.ForwardMm, S.ForwardMm);
        const float Slide = Length2 > 0.f ? Frame.Extraction * 0.18f * ShortSide * rsqrtf(Length2) : 0.f;
        O.X += S.ForwardMm.X * Slide;
        O.Y += S.ForwardMm.Y * Slide;
        if (CenterZ < Frame.MinMm.Z || CenterZ > Frame.MaxMm.Z ||
            !ctvolumerender_intersect_box(Frame, O, D, CenterZ - HalfSheet, CenterZ + HalfSheet, Near, Far))
            return false;

        const float Z = fmaf(D.Z, Near, O.Z);
        const float X = fmaf(D.X, Near, O.X);
        const float Y = fmaf(D.Y, Near, O.Y);
        const float Edge = fminf(fminf(X - Frame.MinMm.X, Frame.MaxMm.X - X),
            fminf(Y - Frame.MinMm.Y, Frame.MaxMm.Y - Y));
        const bool Rim = Edge < 0.006f * ShortSide || fabsf(Z - CenterZ) < HalfSheet * 0.999f;
        const float HU = ctvolumerender_sample_index(G, {X * G.InverseSpacing.X, Y * G.InverseSpacing.Y,
            static_cast<float>(Frame.SelectedSlice)}, false);
        // Match the 2D view with DICOM LINEAR window width 400 and level 50.
        // Undo the display encoding before compositing to match the 2D grayscale.
        const float Gray = powf(__saturatef((HU - 49.5f) / 399.f + 0.5f), 2.2f);
        const float Alpha = Rim ? 0.92f : 0.36f + 0.64f * Frame.Extraction;
        const float Weight = (1.f - Result.w) * Alpha;
        Result.x += Weight * (Rim ? 1.f : Gray);
        Result.y += Weight * (Rim ? 0.56f : Gray);
        Result.z += Weight * (Rim ? 0.035f : Gray);
        Result.w += Weight;
        if (Depth == 0.f)
            Depth = fmaxf(Near, 1.e-5f);
        return false;
    }

    static __global__ void ctvolumerender_kernel(const __grid_constant__ CTVolumeRenderFrame Base)
    {
        __shared__ CTVolumeRenderSharedParams<CTVolumeRenderFrame> Shared;
        __shared__ bool Valid;
        if (threadIdx.x == 0 && threadIdx.y == 0)
            Valid = ctvolumerender_prepare_rays(Shared.init(Base));
        // Threads outside the image must participate in the block barrier.
        __syncthreads();
        const int X = blockIdx.x * blockDim.x + threadIdx.x;
        const int Y = blockIdx.y * blockDim.y + threadIdx.y;
        if (X >= Base.Settings.Width || Y >= Base.Settings.Height)
            return;
        const int Pixel = Y * Base.Settings.Width + X;
        if (!Valid || ctvolumerender_invalid_input(Base.Primary.Grid.Data) || ctvolumerender_invalid_input(Base.Primary.Table) ||
            ctvolumerender_invalid_input(Base.Occupancy))
        {
            const int Channels = Base.ParamCount == CTVolumeRenderDisplayCount ? 5 : 4;
            for (int c = 0; c < Channels; ++c)
                Base.Output[Pixel + c * Base.Stride] = ctvolumerender_invalid_value();
            return;
        }
        const CTVolumeRenderFrame& Frame = Shared.get();
        const auto& S = Frame.Settings;
        float4 Result = make_float4(0.f, 0.f, 0.f, 0.f);
        float Depth = 0.f;
        CTVolumeRenderVector Eye, D;
        const bool RayValid = ctvolumerender_make_ray(Frame, (X + 0.5f) / S.Width - 0.5f, (Y + 0.5f) / S.Height - 0.5f, Eye, D);
        const bool Slicing = Frame.SelectedSlice >= 0;
        // Traverse the three disjoint Z intervals in front-to-back order.
        for (int Part = 0; RayValid && Part < (Slicing ? 3 : 1) && Result.w < S.StopOpacity; ++Part)
        {
            CTVolumeRenderVector O = Eye;
            float Near = 0.f, Far = FLT_MAX;
            if (Slicing)
            {
                const int Side = D.Z < 0.f ? 1 - Part : Part - 1;
                if (!ctvolumerender_slice_interval(Frame, Side, O, D, Near, Far, Result, Depth))
                    continue;
            }
            else if (!ctvolumerender_intersect_box(Frame, O, D, Frame.MinMm.Z, Frame.MaxMm.Z, Near, Far))
                continue;
            const float Phase = S.Lighting.Jitter ? ctvolumerender_jitter(Pixel, S.Lighting.Seed) : 0.5f;
            const float Length = Far - Near;
            for (int I = 0; I < CTVolumeRenderMaxRaySteps; ++I)
            {
                const float Start = I * S.StepMm;
                if (Start >= Length)
                    break;
                const float Delta = fminf(S.StepMm, Length - Start);
                const float T = Near + (Start + Phase * Delta);
                const CTVolumeRenderVector P{fmaf(D.X, T, O.X), fmaf(D.Y, T, O.Y), fmaf(D.Z, T, O.Z)};
                if (Frame.Occupancy)
                {
                    const int Jump = ctvolumerender_skip_steps(Frame, P, D);
                    if (Jump > 0)
                    {
                        I += Jump - 1;
                        continue;
                    }
                }
                ctvolumerender_accumulate(Frame.Primary, S, P, D, Delta, 1.f, Result);
                if (Depth == 0.f && Result.w > 0.f)
                    Depth = fmaxf(T, 1.e-5f);
                if (Result.w >= S.StopOpacity)
                    break;
            }
        }
        Frame.Output[Pixel] = Result.x;
        Frame.Output[Pixel + Frame.Stride] = Result.y;
        Frame.Output[Pixel + 2 * Frame.Stride] = Result.z;
        Frame.Output[Pixel + 3 * Frame.Stride] = Result.w;
        if (Frame.ParamCount == CTVolumeRenderDisplayCount)
            Frame.Output[Pixel + 4 * Frame.Stride] = Depth;
    }

    int ctvolumerender_cuda(const CTVolumeRenderFrame& frame, CudaCompute& cmd, const Option& /*opt*/)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTVolumeRender forward failed  get_stream returned %d", ret);
            return ret;
        }

        const dim3 threads_per_block(16, 16);
        const dim3 blocks_per_grid((frame.Settings.Width + 15) / 16, (frame.Settings.Height + 15) / 16);
        ctvolumerender_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(frame);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTVolumeRender forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -2;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
