// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctminip_cuda.h"

#if NCNN_CUDA

#include "allocator.h"
#include "command.h"
#include <climits>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace ncnn {

    static bool ctminip_spatial_finite(float value)
    {
        return std::isfinite(value);
    }

    static bool ctminip_finite(CTMinIPVector V)
    {
        return ctminip_spatial_finite(V.X) && ctminip_spatial_finite(V.Y) && ctminip_spatial_finite(V.Z);
    }

    static bool ctminip_valid_spacing(CTMinIPVector S)
    {
        return ctminip_finite(S) && S.X > 0.f && S.Y > 0.f && S.Z > 0.f &&
            ctminip_finite({1.f / S.X, 1.f / S.Y, 1.f / S.Z});
    }

    // The kernel fills InverseSpacing before sampling.
    static CTMinIPGrid ctminip_make_grid(const void* Data, int W, int H, int D)
    {
        return {static_cast<const float*>(Data), W, H, D, {}};
    }

    static bool ctminip_valid_planes(const CTMinIPSpatialSettings& S)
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
    static bool ctminip_set_clip(const float* values, int count, CTMinIPVector& lo, CTMinIPVector& hi,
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

    static bool ctminip_param_bool(const ParamDict& pd, int id, bool& value)
    {
        const int flag = pd.get(id, pd.type(id) ? -1 : 0);
        if (flag != 0 && flag != 1)
            return false;
        value = flag != 0;
        return true;
    }

    // ncnn reserves 30 and 31. With 29=1 the last input holds per-call parameters.
    static bool ctminip_dynamic_param(const ParamDict& pd, bool& enabled)
    {
        return ctminip_param_bool(pd, 29, enabled);
    }

    // Convert integer arrays from text models by value, including type 5.
    static bool ctminip_param_array(const ParamDict& pd, int id, float* values, int capacity, int& count)
    {
        count = 0;
        const int type = pd.type(id);
        if (type == 0)
            return true;
        const Mat array = pd.get(id, Mat());
        if (array.empty() || array.dims != 1 || array.elemsize != sizeof(float) ||
            array.elempack != 1 || array.w <= 0 || array.w > capacity)
            return false;
        for (int i = 0; i < array.w; ++i)
        {
            values[i] = type == 5 ? static_cast<float>(static_cast<const int*>(array.data)[i])
                                  : static_cast<const float*>(array.data)[i];
            if (!std::isfinite(values[i]))
                return false;
        }
        count = array.w;
        return true;
    }

    static bool ctminip_param_vec3(const ParamDict& pd, int id, CTMinIPVector& value)
    {
        if (!pd.type(id))
            return true;
        float coords[3];
        int count;
        if (!ctminip_param_array(pd, id, coords, 3, count) || count != 3)
            return false;
        value = {coords[0], coords[1], coords[2]};
        return true;
    }

    static const float* ctminip_param_data(const CudaMat& blob)
    {
        return static_cast<const float*>(blob.gpu_data);
    }

    static int ctminip_forward_error(const char* reason, int code = -1)
    {
        NCNN_LOGE("  *  CUDA CTMinIP forward failed  %s", reason);
        return code;
    }

    static int ctminip_finish_forward(int ret, const CudaMat& output_blob)
    {
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTMinIP forward failed  ctminip_cuda returned %d", ret);
            return ret;
        }
        if (output_blob.empty())
            return ctminip_forward_error("missing output", -100);

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA CTMinIP forward done");
        return 0;
    }

    static bool ctminip_aligned(const CudaMat& blob, size_t alignment)
    {
        // Full CudaMat allocations from CUDA and the built-in pools are already aligned.
        if (blob.refcount && (!blob.allocator || blob.allocator->type != CudaAllocator::Custom))
            return true;
        return reinterpret_cast<std::uintptr_t>(blob.gpu_data) % alignment == 0;
    }

    static int ctminip_check_output(const CudaMat& output)
    {
        if (output.empty())
            return ctminip_forward_error("output allocation failed", -100);
        if (!ctminip_aligned(output, alignof(float)))
            return ctminip_forward_error("misaligned output from custom allocator");
        return 0;
    }

    static int ctminip_validate(const std::vector<CudaMat>& inputs, const std::vector<CudaMat>& outputs,
        CudaCompute& cmd, const Option& opt, CudaAllocator*& allocator)
    {
        if (outputs.size() != 1)
            return ctminip_forward_error("expected one output slot");
        if (!opt.use_cuda)
            return ctminip_forward_error("CUDA is disabled");

        int device = -1;
        const cudaError_t status = cudaGetDevice(&device);
        if (status != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTMinIP forward failed  cudaGetDevice  %s", cudaGetErrorString(status));
            return -2;
        }
        const size_t elemsize = sizeof(float);
        for (size_t i = 0; i < inputs.size(); ++i)
        {
            const CudaMat& m = inputs[i];
            if (&m == &outputs[0])
                return ctminip_forward_error("inplace execution is not supported");
            if (m.empty() || m.elemsize != elemsize || m.dims < 1 || m.dims > 4 ||
                m.w <= 0 || m.h <= 0 || m.d <= 0 || m.c <= 0 || (m.dims < 4 && m.d != 1) ||
                (m.dims < 3 && m.c != 1) || (m.dims == 1 && m.h != 1) ||
                m.cstep > (size_t)INT_MAX / m.c || m.cstep > m.alloc_bytes / elemsize / m.c ||
                (size_t)m.w * m.h > m.cstep / m.d)
            {
                NCNN_LOGE("  *  CUDA CTMinIP forward failed  input_blob[%zu] has invalid shape, stride or storage, expected %zu-byte elements", i, elemsize);
                return -1;
            }

            if (!ctminip_aligned(m, elemsize))
            {
                NCNN_LOGE("  *  CUDA CTMinIP forward failed  input_blob[%zu] requires %zu-byte alignment", i, elemsize);
                return -1;
            }

            cudaPointerAttributes attr{};
            const cudaError_t err = cudaPointerGetAttributes(&attr, m.gpu_data);
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA CTMinIP forward failed  cudaPointerGetAttributes for input_blob[%zu]  %s", i, cudaGetErrorString(err));
                return -2;
            }
            if (attr.type != cudaMemoryTypeDevice || attr.device != device)
                return ctminip_forward_error("input is not in device memory on the current GPU");
        }

        allocator = opt.blob_cudaallocator;
        if (!allocator && opt.use_local_pool_allocator)
        {
            allocator = cmd.blob_allocator();
            if (!allocator)
                return ctminip_forward_error("command blob allocator unavailable", -100);
        }
        return 0;
    }

    static bool ctminip_valid_lighting(const CTMinIPLightingSettings& S)
    {
        const auto Unit = [](float Value) { return Value >= 0.f && Value <= 1.f; };
        if (!Unit(S.Ambient) || !Unit(S.Diffuse) || !Unit(S.Specular) ||
            !(S.SpecularPower > 0.f) || !std::isfinite(S.SpecularPower) ||
            S.GradientOpacityCount < 0 || S.GradientOpacityCount > S.MaxPoints)
            return false;

        for (float Component : S.LightDirection)
            if (!std::isfinite(Component))
                return false;

        for (int I = 0; I < S.GradientOpacityCount; ++I)
        {
            const CTMinIPGradientOpacityPoint& Point = S.GradientOpacity[I];
            if (!std::isfinite(Point.Magnitude) || Point.Magnitude < 0.f || !Unit(Point.Opacity) ||
                (I > 0 && Point.Magnitude <= S.GradientOpacity[I - 1].Magnitude))
                return false;
        }
        return true;
    }

    static bool ctminip_gradient_curve(CTMinIPLightingSettings& settings, const float* values, int count)
    {
        if (count < 0 || count > 2 * CTMinIPLightingSettings::MaxPoints || count % 2 != 0 || (count && !values))
            return false;
        settings.GradientOpacityCount = count / 2;
        for (int i = 0; i < settings.GradientOpacityCount; ++i)
            settings.GradientOpacity[i] = {values[i * 2], values[i * 2 + 1]};
        return ctminip_valid_lighting(settings);
    }

    static bool ctminip_valid_sampling(float Step, const CTMinIPSamplingSettings& S)
    {
        using std::isfinite;
        return (S.Quality == CTMinIPQuality::Normal || S.Quality == CTMinIPQuality::Adaptive ||
                S.Quality == CTMinIPQuality::Maximum) &&
            Step > 0.f && isfinite(Step) && isfinite(1.f / Step) &&
            S.TargetFPS > 0.f && isfinite(S.TargetFPS) &&
            S.MaxStepScale >= 1.f && isfinite(S.MaxStepScale * Step) &&
            S.LastFrameMs >= 0.f && isfinite(S.LastFrameMs) &&
            S.LastStepMm >= 0.f && isfinite(S.LastStepMm);
    }

    static constexpr int CTMinIPCameraCount = 13;

    static constexpr int CTMinIPFrameCount = 24;

    static bool ctminip_make_ray_volume(const CudaMat& Volume, const CudaMat* Table, CTMinIPVector Spacing,
        float MinHU, float MaxHU, CTMinIPVolume& Out)
    {
        if (Volume.dims != 4 || Volume.c != 1 || !ctminip_valid_spacing(Spacing))
            return false;
        Out.Grid = ctminip_make_grid(Volume.gpu_data, Volume.w, Volume.h, Volume.d);
        if (!Table)
            return true;
        const float Range = MaxHU - MinHU;
        if (!(Range > 0.f) || !std::isfinite(Range) || !std::isfinite(1.f / Range) ||
            Table->dims != 2 || Table->w != 4 || Table->h < 2 || Table->h > 16777216 ||
            !ctminip_aligned(*Table, alignof(float4)))
            return false;
        Out.Table = static_cast<const float*>(Table->gpu_data);
        Out.Last = Table->h - 1;
        Out.MinHU = MinHU;
        Out.MaxHU = MaxHU;
        return true;
    }

    static bool ctminip_valid_ray_settings(const CTMinIPSettings& S)
    {
        const auto& F = S.ForwardMm;
        return S.Width > 0 && S.Height > 0 && S.Width <= 16384 && S.Height <= 16384 &&
            ctminip_valid_spacing(S.SpacingMm) && ctminip_finite(S.EyeMm) && ctminip_finite(F) &&
            ctminip_finite(S.SpanXmm) && ctminip_finite(S.SpanYmm) && (F.X != 0.f || F.Y != 0.f || F.Z != 0.f) &&
            ctminip_valid_sampling(S.StepMm, S.Sampling) && ctminip_valid_lighting(S.Lighting) &&
            std::isfinite(S.Spatial.FillHU) && S.OpacityReferenceMm > 0.f && std::isfinite(S.OpacityReferenceMm) &&
            S.StopOpacity > 0.f && S.StopOpacity <= 1.f && S.SecondOpacityScale >= 0.f &&
            std::isfinite(S.SecondOpacityScale) && S.MaxHU > S.MinHU && std::isfinite(S.MaxHU - S.MinHU) &&
            S.SecondMaxHU > S.SecondMinHU && std::isfinite(S.SecondMaxHU - S.SecondMinHU);
    }

    static bool ctminip_ray_feedback(const float* values, CTMinIPSamplingSettings& S)
    {
        if (values[0] != 0.f && values[0] != 1.f)
            return false;
        S.Interacting = values[0] != 0.f;
        S.LastFrameMs = values[1];
        S.LastStepMm = values[2];
        return true;
    }

    static int ctminip_load_ray_params(const ParamDict& pd, CTMinIPSettings& settings, bool& dynamic_params)
    {
        // Reject incompatible parameter types before ParamDict substitutes defaults.
        for (int id : {2, 4, 5, 12, 13, 15, 23, 24, 25, 26, 27})
            if (pd.type(id) > 3)
                return -1;
        CTMinIPSettings S{};
        S.Width = pd.get(0, 0);
        S.Height = pd.get(1, 0);
        S.StepMm = pd.get(2, S.StepMm);
        S.MinHU = pd.get(4, S.MinHU);
        S.MaxHU = pd.get(5, S.MaxHU);
        if (!ctminip_param_vec3(pd, 3, S.SpacingMm) || !ctminip_param_vec3(pd, 6, S.EyeMm) ||
            !ctminip_param_vec3(pd, 7, S.ForwardMm) || !ctminip_param_vec3(pd, 8, S.SpanXmm) ||
            !ctminip_param_vec3(pd, 9, S.SpanYmm) || !ctminip_param_bool(pd, 10, S.Orthographic))
            return -1;

        float clip[30];
        int count;
        if (!ctminip_param_array(pd, 11, clip, 30, count) ||
            (count && !ctminip_set_clip(clip, count, S.ClipMin, S.ClipMax, S.Spatial)))
            return -1;
        S.OpacityReferenceMm = pd.get(12, S.OpacityReferenceMm);
        S.StopOpacity = pd.get(13, S.StopOpacity);
        S.Spatial.FillHU = pd.get(15, S.Spatial.FillHU);

        auto& L = S.Lighting;
        const int seed = pd.get(18, pd.type(18) ? -1 : 0);
        if (!ctminip_param_bool(pd, 14, S.Spatial.Nearest) || !ctminip_param_bool(pd, 16, L.Shade) ||
            !ctminip_param_bool(pd, 17, L.Jitter) || seed < 0)
            return -1;
        L.Seed = static_cast<unsigned int>(seed);
        float material[4];
        if (!ctminip_param_array(pd, 19, material, 4, count) || (count && count != 4))
            return -1;
        if (count)
        {
            L.Ambient = material[0];
            L.Diffuse = material[1];
            L.Specular = material[2];
            L.SpecularPower = material[3];
        }
        float curve[2 * CTMinIPLightingSettings::MaxPoints];
        if (!ctminip_param_array(pd, 20, L.LightDirection, 3, count) || (count && count != 3) ||
            !ctminip_param_array(pd, 21, curve, 2 * CTMinIPLightingSettings::MaxPoints, count) ||
            !ctminip_gradient_curve(L, curve, count))
            return -1;

        S.Sampling.Quality = static_cast<CTMinIPQuality>(pd.get(22, pd.type(22) ? -1 : 0));
        S.Sampling.TargetFPS = pd.get(23, S.Sampling.TargetFPS);
        S.Sampling.MaxStepScale = pd.get(24, S.Sampling.MaxStepScale);
        S.SecondMinHU = pd.get(25, S.SecondMinHU);
        S.SecondMaxHU = pd.get(26, S.SecondMaxHU);
        S.SecondOpacityScale = pd.get(27, S.SecondOpacityScale);
        float feedback[3];
        if (!ctminip_param_array(pd, 28, feedback, 3, count) ||
            (count && (count != 3 || !ctminip_ray_feedback(feedback, S.Sampling))) ||
            !ctminip_dynamic_param(pd, dynamic_params) || !ctminip_valid_ray_settings(S))
            return -1;
        settings = S;
        return 0;
    }

    static int ctminip_prepare_ray_frame(const CTMinIPSettings& Settings, bool Dynamic,
        const std::vector<CudaMat>& Inputs, std::vector<CudaMat>& Outputs, CudaCompute& cmd, const Option& Options, CTMinIPFrame& Frame)
    {
        if (Inputs.empty())
            return ctminip_forward_error("expected a volume input");
        const size_t Count = Inputs.size() - (Dynamic ? 1 : 0);
        if (Count != 1 && Count != 2)
            return ctminip_forward_error("invalid volume, transfer table or occupancy input count");
        CudaAllocator* Allocator = nullptr;
        const int Status = ctminip_validate(Inputs, Outputs, cmd, Options, Allocator);
        if (Status != 0)
            return Status;

        if (!ctminip_valid_ray_settings(Settings))
            return ctminip_forward_error("invalid ray settings");
        Frame.Settings = Settings;
        if (Dynamic)
        {
            const auto& Params = Inputs.back();
            const int CountAfterFrame = Params.w - CTMinIPFrameCount;
            if (Params.dims != 1 || (Params.w != CTMinIPCameraCount && Params.w != CTMinIPFrameCount &&
                (CountAfterFrame < 6 || CountAfterFrame > 30 || (CountAfterFrame - 6) % 4 != 0)))
                return ctminip_forward_error("invalid dynamic camera or frame length");
            Frame.Params = ctminip_param_data(Params);
            Frame.ParamCount = Params.w;
        }
        const auto& V = Frame.Settings;
        const auto& Volume = Inputs[0];
        const auto S = V.SpacingMm;
        if (!ctminip_make_ray_volume(Volume, Count > 1 ? &Inputs[1] : nullptr, S, V.MinHU, V.MaxHU, Frame.Primary))
            return ctminip_forward_error("expected a 4D scalar volume and an optional 4-column table");
        CudaMat& Output = Outputs[0];
        if (Frame.Primary.Table)
            Output.create(V.Width, V.Height, 4, sizeof(float), Allocator);
        else
            Output.create(V.Width, V.Height, sizeof(float), Allocator);
        const int output_status = ctminip_check_output(Output);
        if (output_status != 0)
            return output_status;
        Frame.Output = static_cast<float*>(Output.gpu_data);
        Frame.Stride = static_cast<int>(Output.cstep);
        return 0;
    }

    CTMinIP_cuda::CTMinIP_cuda()
    {
        one_blob_only = false;
        support_inplace = false;
        support_cuda = true;
    }

    int CTMinIP_cuda::load_param(const ParamDict& pd)
    {
        return ctminip_load_ray_params(pd, settings, dynamic_params);
    }

    int CTMinIP_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
        CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA CTMinIP forward  width=%d height=%d step_mm=%.4f dynamic=%d", settings.Width, settings.Height, settings.StepMm, dynamic_params);
        CTMinIPFrame frame{};
        const int status = ctminip_prepare_ray_frame(settings, dynamic_params,
            input_blobs, output_blobs, cmd, opt, frame);
        if (status != 0)
            return status;

        const int ret = ctminip_cuda(frame, cmd, opt);
        return ctminip_finish_forward(ret, output_blobs[0]);
    }

} // namespace ncnn

#endif // NCNN_CUDA
