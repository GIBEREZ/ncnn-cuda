// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctemptyspaceskipping_cuda.h"

#if NCNN_CUDA

#include "allocator.h"
#include "command.h"
#include <climits>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace ncnn {

    static bool ctemptyspaceskipping_spatial_finite(float value)
    {
        return std::isfinite(value);
    }

    static bool ctemptyspaceskipping_finite(CTEmptySpaceSkippingVector V)
    {
        return ctemptyspaceskipping_spatial_finite(V.X) && ctemptyspaceskipping_spatial_finite(V.Y) && ctemptyspaceskipping_spatial_finite(V.Z);
    }

    static bool ctemptyspaceskipping_valid_spacing(CTEmptySpaceSkippingVector S)
    {
        return ctemptyspaceskipping_finite(S) && S.X > 0.f && S.Y > 0.f && S.Z > 0.f &&
            ctemptyspaceskipping_finite({1.f / S.X, 1.f / S.Y, 1.f / S.Z});
    }

    // The kernel fills InverseSpacing before sampling.
    static CTEmptySpaceSkippingGrid ctemptyspaceskipping_make_grid(const void* Data, int W, int H, int D)
    {
        return {static_cast<const float*>(Data), W, H, D, {}};
    }

    static bool ctemptyspaceskipping_param_bool(const ParamDict& pd, int id, bool& value)
    {
        const int flag = pd.get(id, pd.type(id) ? -1 : 0);
        if (flag != 0 && flag != 1)
            return false;
        value = flag != 0;
        return true;
    }

    // ncnn reserves 30 and 31. With 29=1 the last input holds per-call parameters.
    static bool ctemptyspaceskipping_dynamic_param(const ParamDict& pd, bool& enabled)
    {
        return ctemptyspaceskipping_param_bool(pd, 29, enabled);
    }

    // Convert integer arrays from text models by value, including type 5.
    static bool ctemptyspaceskipping_param_array(const ParamDict& pd, int id, float* values, int capacity, int& count)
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

    static bool ctemptyspaceskipping_param_vec3(const ParamDict& pd, int id, CTEmptySpaceSkippingVector& value)
    {
        if (!pd.type(id))
            return true;
        float coords[3];
        int count;
        if (!ctemptyspaceskipping_param_array(pd, id, coords, 3, count) || count != 3)
            return false;
        value = {coords[0], coords[1], coords[2]};
        return true;
    }

    // The host validates the shape while the parameter values stay on device.
    static bool ctemptyspaceskipping_param_shape(const CudaMat& blob, int count)
    {
        return count > 0 && blob.dims == 1 && blob.w == count;
    }

    static const float* ctemptyspaceskipping_param_data(const CudaMat& blob)
    {
        return static_cast<const float*>(blob.gpu_data);
    }

    static int ctemptyspaceskipping_forward_error(const char* reason, int code = -1)
    {
        NCNN_LOGE("  *  CUDA CTEmptySpaceSkipping forward failed  %s", reason);
        return code;
    }

    static int ctemptyspaceskipping_finish_forward(int ret, const CudaMat& output_blob)
    {
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTEmptySpaceSkipping forward failed  ctemptyspaceskipping_cuda returned %d", ret);
            return ret;
        }
        if (output_blob.empty())
            return ctemptyspaceskipping_forward_error("missing output", -100);

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA CTEmptySpaceSkipping forward done");
        return 0;
    }

    static bool ctemptyspaceskipping_aligned(const CudaMat& blob, size_t alignment)
    {
        // Full CudaMat allocations from CUDA and the built-in pools are already aligned.
        if (blob.refcount && (!blob.allocator || blob.allocator->type != CudaAllocator::Custom))
            return true;
        return reinterpret_cast<std::uintptr_t>(blob.gpu_data) % alignment == 0;
    }

    static int ctemptyspaceskipping_check_output(const CudaMat& output)
    {
        if (output.empty())
            return ctemptyspaceskipping_forward_error("output allocation failed", -100);
        if (!ctemptyspaceskipping_aligned(output, alignof(float)))
            return ctemptyspaceskipping_forward_error("misaligned output from custom allocator");
        return 0;
    }

    static int ctemptyspaceskipping_validate(const std::vector<CudaMat>& inputs, const std::vector<CudaMat>& outputs,
        CudaCompute& cmd, const Option& opt, CudaAllocator*& allocator)
    {
        if (outputs.size() != 1)
            return ctemptyspaceskipping_forward_error("expected one output slot");
        if (!opt.use_cuda)
            return ctemptyspaceskipping_forward_error("CUDA is disabled");

        int device = -1;
        const cudaError_t status = cudaGetDevice(&device);
        if (status != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTEmptySpaceSkipping forward failed  cudaGetDevice  %s", cudaGetErrorString(status));
            return -2;
        }
        const size_t elemsize = sizeof(float);
        for (size_t i = 0; i < inputs.size(); ++i)
        {
            const CudaMat& m = inputs[i];
            if (&m == &outputs[0])
                return ctemptyspaceskipping_forward_error("inplace execution is not supported");
            if (m.empty() || m.elemsize != elemsize || m.dims < 1 || m.dims > 4 ||
                m.w <= 0 || m.h <= 0 || m.d <= 0 || m.c <= 0 || (m.dims < 4 && m.d != 1) ||
                (m.dims < 3 && m.c != 1) || (m.dims == 1 && m.h != 1) ||
                m.cstep > (size_t)INT_MAX / m.c || m.cstep > m.alloc_bytes / elemsize / m.c ||
                (size_t)m.w * m.h > m.cstep / m.d)
            {
                NCNN_LOGE("  *  CUDA CTEmptySpaceSkipping forward failed  input_blob[%zu] has invalid shape, stride or storage, expected %zu-byte elements", i, elemsize);
                return -1;
            }

            if (!ctemptyspaceskipping_aligned(m, elemsize))
            {
                NCNN_LOGE("  *  CUDA CTEmptySpaceSkipping forward failed  input_blob[%zu] requires %zu-byte alignment", i, elemsize);
                return -1;
            }

            cudaPointerAttributes attr{};
            const cudaError_t err = cudaPointerGetAttributes(&attr, m.gpu_data);
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA CTEmptySpaceSkipping forward failed  cudaPointerGetAttributes for input_blob[%zu]  %s", i, cudaGetErrorString(err));
                return -2;
            }
            if (attr.type != cudaMemoryTypeDevice || attr.device != device)
                return ctemptyspaceskipping_forward_error("input is not in device memory on the current GPU");
        }

        allocator = opt.blob_cudaallocator;
        if (!allocator && opt.use_local_pool_allocator)
        {
            allocator = cmd.blob_allocator();
            if (!allocator)
                return ctemptyspaceskipping_forward_error("command blob allocator unavailable", -100);
        }
        return 0;
    }

    static constexpr int CTEmptySpaceSkippingBrickSize = 8;

    static int ctemptyspaceskipping_brick_count(int N)
    {
        return (N - 1) / CTEmptySpaceSkippingBrickSize + 1;
    }

    static bool ctemptyspaceskipping_make_ray_volume(const CudaMat& Volume, const CudaMat* Table, CTEmptySpaceSkippingVector Spacing,
        float MinHU, float MaxHU, CTEmptySpaceSkippingVolume& Out)
    {
        if (Volume.dims != 4 || Volume.c != 1 || !ctemptyspaceskipping_valid_spacing(Spacing))
            return false;
        Out.Grid = ctemptyspaceskipping_make_grid(Volume.gpu_data, Volume.w, Volume.h, Volume.d);
        if (!Table)
            return true;
        const float Range = MaxHU - MinHU;
        if (!(Range > 0.f) || !std::isfinite(Range) || !std::isfinite(1.f / Range) ||
            Table->dims != 2 || Table->w != 4 || Table->h < 2 || Table->h > 16777216 ||
            !ctemptyspaceskipping_aligned(*Table, alignof(float4)))
            return false;
        Out.Table = static_cast<const float*>(Table->gpu_data);
        Out.Last = Table->h - 1;
        Out.MinHU = MinHU;
        Out.MaxHU = MaxHU;
        return true;
    }

    CTEmptySpaceSkipping_cuda::CTEmptySpaceSkipping_cuda()
    {
        one_blob_only = false;
        support_inplace = false;
        support_cuda = true;
    }

    int CTEmptySpaceSkipping_cuda::load_param(const ParamDict& pd)
    {
        if (pd.type(0) > 3 || pd.type(1) > 3)
            return -1;
        min_hu = pd.get(0, -1024.f);
        max_hu = pd.get(1, 3071.f);
        spacing = {1.f, 1.f, 1.f};
        return max_hu > min_hu && std::isfinite(max_hu - min_hu) && ctemptyspaceskipping_param_vec3(pd, 2, spacing) &&
            ctemptyspaceskipping_valid_spacing(spacing) && ctemptyspaceskipping_dynamic_param(pd, dynamic_params) ? 0 : -1;
    }

    int CTEmptySpaceSkipping_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
        CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA CTEmptySpaceSkipping forward  min_hu=%.4f max_hu=%.4f dynamic=%d", min_hu, max_hu, dynamic_params);
        if (input_blobs.size() != (dynamic_params ? 3u : 2u))
            return ctemptyspaceskipping_forward_error("unexpected input count");

        CudaAllocator* allocator = nullptr;
        const int status = ctemptyspaceskipping_validate(input_blobs, output_blobs, cmd, opt, allocator);
        if (status != 0)
            return status;

        CudaMat& output_blob = output_blobs[0];
        if (dynamic_params && !ctemptyspaceskipping_param_shape(input_blobs.back(), 2))
            return ctemptyspaceskipping_forward_error("expected two HU bounds");
        CTEmptySpaceSkippingVolume Volume{};
        if (!ctemptyspaceskipping_make_ray_volume(input_blobs[0], &input_blobs[1], spacing, min_hu, max_hu, Volume))
            return ctemptyspaceskipping_forward_error("invalid volume, spacing or RGBA table");
        output_blob.create(ctemptyspaceskipping_brick_count(Volume.Grid.W), ctemptyspaceskipping_brick_count(Volume.Grid.H), ctemptyspaceskipping_brick_count(Volume.Grid.D),
            1, sizeof(float), allocator);
        const int output_status = ctemptyspaceskipping_check_output(output_blob);
        if (output_status != 0)
            return output_status;

        const int ret = ctemptyspaceskipping_cuda(Volume, output_blob, dynamic_params ? ctemptyspaceskipping_param_data(input_blobs.back()) : nullptr, cmd, opt);
        return ctemptyspaceskipping_finish_forward(ret, output_blob);
    }

} // namespace ncnn

#endif // NCNN_CUDA
