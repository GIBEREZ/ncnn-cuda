// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctadaptivesampling_cuda.h"

#if NCNN_CUDA

#include "allocator.h"
#include "command.h"
#include <climits>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace ncnn {

    static bool ctadaptivesampling_param_bool(const ParamDict& pd, int id, bool& value)
    {
        const int flag = pd.get(id, pd.type(id) ? -1 : 0);
        if (flag != 0 && flag != 1)
            return false;
        value = flag != 0;
        return true;
    }

    // ncnn reserves 30 and 31. With 29=1 the last input holds per-call parameters.
    static bool ctadaptivesampling_dynamic_param(const ParamDict& pd, bool& enabled)
    {
        return ctadaptivesampling_param_bool(pd, 29, enabled);
    }

    // The host validates the shape while the parameter values stay on device.
    static bool ctadaptivesampling_param_shape(const CudaMat& blob, int count)
    {
        return count > 0 && blob.dims == 1 && blob.w == count;
    }

    static const float* ctadaptivesampling_param_data(const CudaMat& blob)
    {
        return static_cast<const float*>(blob.gpu_data);
    }

    static int ctadaptivesampling_forward_error(const char* reason, int code = -1)
    {
        NCNN_LOGE("  *  CUDA CTAdaptiveSampling forward failed  %s", reason);
        return code;
    }

    static int ctadaptivesampling_finish_forward(int ret, const CudaMat& output_blob)
    {
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTAdaptiveSampling forward failed  ctadaptivesampling_cuda returned %d", ret);
            return ret;
        }
        if (output_blob.empty())
            return ctadaptivesampling_forward_error("missing output", -100);

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA CTAdaptiveSampling forward done");
        return 0;
    }

    static bool ctadaptivesampling_aligned(const CudaMat& blob, size_t alignment)
    {
        // Full CudaMat allocations from CUDA and the built-in pools are already aligned.
        if (blob.refcount && (!blob.allocator || blob.allocator->type != CudaAllocator::Custom))
            return true;
        return reinterpret_cast<std::uintptr_t>(blob.gpu_data) % alignment == 0;
    }

    static int ctadaptivesampling_check_output(const CudaMat& output)
    {
        if (output.empty())
            return ctadaptivesampling_forward_error("output allocation failed", -100);
        if (!ctadaptivesampling_aligned(output, alignof(float)))
            return ctadaptivesampling_forward_error("misaligned output from custom allocator");
        return 0;
    }

    static int ctadaptivesampling_validate(const std::vector<CudaMat>& inputs, const std::vector<CudaMat>& outputs,
        CudaCompute& cmd, const Option& opt, CudaAllocator*& allocator)
    {
        if (outputs.size() != 1)
            return ctadaptivesampling_forward_error("expected one output slot");
        if (!opt.use_cuda)
            return ctadaptivesampling_forward_error("CUDA is disabled");

        int device = -1;
        const cudaError_t status = cudaGetDevice(&device);
        if (status != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTAdaptiveSampling forward failed  cudaGetDevice  %s", cudaGetErrorString(status));
            return -2;
        }
        const size_t elemsize = sizeof(float);
        for (size_t i = 0; i < inputs.size(); ++i)
        {
            const CudaMat& m = inputs[i];
            if (&m == &outputs[0])
                return ctadaptivesampling_forward_error("inplace execution is not supported");
            if (m.empty() || m.elemsize != elemsize || m.dims < 1 || m.dims > 4 ||
                m.w <= 0 || m.h <= 0 || m.d <= 0 || m.c <= 0 || (m.dims < 4 && m.d != 1) ||
                (m.dims < 3 && m.c != 1) || (m.dims == 1 && m.h != 1) ||
                m.cstep > (size_t)INT_MAX / m.c || m.cstep > m.alloc_bytes / elemsize / m.c ||
                (size_t)m.w * m.h > m.cstep / m.d)
            {
                NCNN_LOGE("  *  CUDA CTAdaptiveSampling forward failed  input_blob[%zu] has invalid shape, stride or storage, expected %zu-byte elements", i, elemsize);
                return -1;
            }

            if (!ctadaptivesampling_aligned(m, elemsize))
            {
                NCNN_LOGE("  *  CUDA CTAdaptiveSampling forward failed  input_blob[%zu] requires %zu-byte alignment", i, elemsize);
                return -1;
            }

            cudaPointerAttributes attr{};
            const cudaError_t err = cudaPointerGetAttributes(&attr, m.gpu_data);
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA CTAdaptiveSampling forward failed  cudaPointerGetAttributes for input_blob[%zu]  %s", i, cudaGetErrorString(err));
                return -2;
            }
            if (attr.type != cudaMemoryTypeDevice || attr.device != device)
                return ctadaptivesampling_forward_error("input is not in device memory on the current GPU");
        }

        allocator = opt.blob_cudaallocator;
        if (!allocator && opt.use_local_pool_allocator)
        {
            allocator = cmd.blob_allocator();
            if (!allocator)
                return ctadaptivesampling_forward_error("command blob allocator unavailable", -100);
        }
        return 0;
    }

    static bool ctadaptivesampling_valid_sampling(float Step, const CTAdaptiveSamplingSettings& S)
    {
        using std::isfinite;
        return (S.Quality == CTAdaptiveSamplingQuality::Normal || S.Quality == CTAdaptiveSamplingQuality::Adaptive ||
                S.Quality == CTAdaptiveSamplingQuality::Maximum) &&
            Step > 0.f && isfinite(Step) && isfinite(1.f / Step) &&
            S.TargetFPS > 0.f && isfinite(S.TargetFPS) &&
            S.MaxStepScale >= 1.f && isfinite(S.MaxStepScale * Step) &&
            S.LastFrameMs >= 0.f && isfinite(S.LastFrameMs) &&
            S.LastStepMm >= 0.f && isfinite(S.LastStepMm);
    }

    CTAdaptiveSampling_cuda::CTAdaptiveSampling_cuda()
    {
        one_blob_only = false;
        support_inplace = false;
        support_cuda = true;
    }

    int CTAdaptiveSampling_cuda::load_param(const ParamDict& pd)
    {
        if (pd.type(0) > 3 || pd.type(1) > 2 || pd.type(2) > 3 || pd.type(3) > 3 ||
            pd.type(5) > 3 || pd.type(6) > 3 || !ctadaptivesampling_dynamic_param(pd, dynamic_params))
            return -1;
        step_mm = pd.get(0, 0.5f);
        sampling = {};
        sampling.Quality = static_cast<CTAdaptiveSamplingQuality>(pd.get(1, 0));
        sampling.TargetFPS = pd.get(2, sampling.TargetFPS);
        sampling.MaxStepScale = pd.get(3, sampling.MaxStepScale);
        if (!ctadaptivesampling_param_bool(pd, 4, sampling.Interacting))
            return -1;
        sampling.LastFrameMs = pd.get(5, 0.f);
        sampling.LastStepMm = pd.get(6, 0.f);
        return ctadaptivesampling_valid_sampling(step_mm, sampling) ? 0 : -1;
    }

    int CTAdaptiveSampling_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
        CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA CTAdaptiveSampling forward  step_mm=%.4f quality=%d dynamic=%d", step_mm, (int)sampling.Quality, dynamic_params);
        if (input_blobs.size() != (dynamic_params ? 1u : 0u))
            return ctadaptivesampling_forward_error("unexpected input count");

        CudaAllocator* allocator = nullptr;
        const int status = ctadaptivesampling_validate(input_blobs, output_blobs, cmd, opt, allocator);
        if (status != 0)
            return status;

        if (dynamic_params && !ctadaptivesampling_param_shape(input_blobs[0], 3))
            return ctadaptivesampling_forward_error("expected three sampling feedback values");
        CudaMat& output_blob = output_blobs[0];
        output_blob.create(1, sizeof(float), allocator);
        const int output_status = ctadaptivesampling_check_output(output_blob);
        if (output_status != 0)
            return output_status;

        const int ret = ctadaptivesampling_cuda(output_blob, step_mm, sampling,
            dynamic_params ? ctadaptivesampling_param_data(input_blobs[0]) : nullptr, cmd, opt);
        return ctadaptivesampling_finish_forward(ret, output_blob);
    }

} // namespace ncnn

#endif // NCNN_CUDA
