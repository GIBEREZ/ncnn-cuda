// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctresample_cuda.h"

#if NCNN_CUDA

#include "allocator.h"
#include "command.h"
#include <climits>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace ncnn {

    static bool ctresample_spatial_finite(float value)
    {
        return std::isfinite(value);
    }

    static bool ctresample_finite(CTResampleVector V)
    {
        return ctresample_spatial_finite(V.X) && ctresample_spatial_finite(V.Y) && ctresample_spatial_finite(V.Z);
    }

    static bool ctresample_valid_spacing(CTResampleVector S)
    {
        return ctresample_finite(S) && S.X > 0.f && S.Y > 0.f && S.Z > 0.f &&
            ctresample_finite({1.f / S.X, 1.f / S.Y, 1.f / S.Z});
    }

    // The inverse map stores origin and three axis vectors in input millimeters.
    static bool ctresample_set_transform(CTResampleSettings& S, const float* values)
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

    static bool ctresample_param_bool(const ParamDict& pd, int id, bool& value)
    {
        const int flag = pd.get(id, pd.type(id) ? -1 : 0);
        if (flag != 0 && flag != 1)
            return false;
        value = flag != 0;
        return true;
    }

    // ncnn reserves 30 and 31. With 29=1 the last input holds per-call parameters.
    static bool ctresample_dynamic_param(const ParamDict& pd, bool& enabled)
    {
        return ctresample_param_bool(pd, 29, enabled);
    }

    static bool ctresample_param_spacing(const ParamDict& pd, CTResampleVector& spacing)
    {
        for (int i = 0; i < 3; ++i)
            if (pd.type(i) > 3)
                return false;
        spacing = {pd.get(0, 1.f), pd.get(1, 1.f), pd.get(2, 1.f)};
        return ctresample_valid_spacing(spacing);
    }

    // Convert integer arrays from text models by value, including type 5.
    static bool ctresample_param_array(const ParamDict& pd, int id, float* values, int capacity, int& count)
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

    // The host validates the shape while the parameter values stay on device.
    static bool ctresample_param_shape(const CudaMat& blob, int count)
    {
        return count > 0 && blob.dims == 1 && blob.w == count;
    }

    static const float* ctresample_param_data(const CudaMat& blob)
    {
        return static_cast<const float*>(blob.gpu_data);
    }

    static int ctresample_forward_error(const char* reason, int code = -1)
    {
        NCNN_LOGE("  *  CUDA CTResample forward failed  %s", reason);
        return code;
    }

    static int ctresample_finish_forward(int ret, const CudaMat& output_blob)
    {
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTResample forward failed  ctresample_cuda returned %d", ret);
            return ret;
        }
        if (output_blob.empty())
            return ctresample_forward_error("missing output", -100);

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA CTResample forward done");
        return 0;
    }

    static bool ctresample_aligned(const CudaMat& blob, size_t alignment)
    {
        // Full CudaMat allocations from CUDA and the built-in pools are already aligned.
        if (blob.refcount && (!blob.allocator || blob.allocator->type != CudaAllocator::Custom))
            return true;
        return reinterpret_cast<std::uintptr_t>(blob.gpu_data) % alignment == 0;
    }

    static int ctresample_check_output(const CudaMat& output)
    {
        if (output.empty())
            return ctresample_forward_error("output allocation failed", -100);
        if (!ctresample_aligned(output, alignof(float)))
            return ctresample_forward_error("misaligned output from custom allocator");
        return 0;
    }

    static int ctresample_validate(const std::vector<CudaMat>& inputs, const std::vector<CudaMat>& outputs,
        CudaCompute& cmd, const Option& opt, CudaAllocator*& allocator)
    {
        if (outputs.size() != 1)
            return ctresample_forward_error("expected one output slot");
        if (!opt.use_cuda)
            return ctresample_forward_error("CUDA is disabled");

        int device = -1;
        const cudaError_t status = cudaGetDevice(&device);
        if (status != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTResample forward failed  cudaGetDevice  %s", cudaGetErrorString(status));
            return -2;
        }
        const size_t elemsize = sizeof(float);
        for (size_t i = 0; i < inputs.size(); ++i)
        {
            const CudaMat& m = inputs[i];
            if (&m == &outputs[0])
                return ctresample_forward_error("inplace execution is not supported");
            if (m.empty() || m.elemsize != elemsize || m.dims < 1 || m.dims > 4 ||
                m.w <= 0 || m.h <= 0 || m.d <= 0 || m.c <= 0 || (m.dims < 4 && m.d != 1) ||
                (m.dims < 3 && m.c != 1) || (m.dims == 1 && m.h != 1) ||
                m.cstep > (size_t)INT_MAX / m.c || m.cstep > m.alloc_bytes / elemsize / m.c ||
                (size_t)m.w * m.h > m.cstep / m.d)
            {
                NCNN_LOGE("  *  CUDA CTResample forward failed  input_blob[%zu] has invalid shape, stride or storage, expected %zu-byte elements", i, elemsize);
                return -1;
            }

            if (!ctresample_aligned(m, elemsize))
            {
                NCNN_LOGE("  *  CUDA CTResample forward failed  input_blob[%zu] requires %zu-byte alignment", i, elemsize);
                return -1;
            }

            cudaPointerAttributes attr{};
            const cudaError_t err = cudaPointerGetAttributes(&attr, m.gpu_data);
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA CTResample forward failed  cudaPointerGetAttributes for input_blob[%zu]  %s", i, cudaGetErrorString(err));
                return -2;
            }
            if (attr.type != cudaMemoryTypeDevice || attr.device != device)
                return ctresample_forward_error("input is not in device memory on the current GPU");
        }

        allocator = opt.blob_cudaallocator;
        if (!allocator && opt.use_local_pool_allocator)
        {
            allocator = cmd.blob_allocator();
            if (!allocator)
                return ctresample_forward_error("command blob allocator unavailable", -100);
        }
        return 0;
    }

    CTResample_cuda::CTResample_cuda()
    {
        one_blob_only = false;
        support_inplace = false;
        support_cuda = true;
    }

    int CTResample_cuda::load_param(const ParamDict& pd)
    {
        if (pd.type(3) > 3)
            return -1;
        spatial = {};
        spatial.FillHU = pd.get(3, -1000.f);
        spatial.Width = pd.get(5, 0);
        spatial.Height = pd.get(6, 0);
        spatial.Depth = pd.get(7, 0);
        if (spatial.Width <= 0 || spatial.Height <= 0 || spatial.Depth <= 0 ||
            spatial.Width > (INT_MAX - 3) / spatial.Height / spatial.Depth || !std::isfinite(spatial.FillHU) ||
            !ctresample_param_spacing(pd, spacing) || !ctresample_param_bool(pd, 4, spatial.Nearest) ||
            !ctresample_dynamic_param(pd, dynamic_params))
            return -1;

        if (pd.type(8))
        {
            float values[12];
            int count = 0;
            if (!ctresample_param_array(pd, 8, values, 12, count) || count != 12 || !ctresample_set_transform(spatial, values))
                return -1;
        }
        return 0;
    }

    int CTResample_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
        CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA CTResample forward  width=%d height=%d depth=%d dynamic=%d", spatial.Width, spatial.Height, spatial.Depth, dynamic_params);
        if (input_blobs.size() != (dynamic_params ? 2u : 1u))
            return ctresample_forward_error("unexpected input count");

        CudaAllocator* allocator = nullptr;
        const int status = ctresample_validate(input_blobs, output_blobs, cmd, opt, allocator);
        if (status != 0)
            return status;

        const auto& input_blob = input_blobs[0];
        if (input_blob.dims != 4 || input_blob.c != 1)
            return ctresample_forward_error("expected a single-channel 4D volume");

        if (dynamic_params && !ctresample_param_shape(input_blobs[1], 12))
            return ctresample_forward_error("expected a 12-element affine transform");
        CudaMat& output_blob = output_blobs[0];
        output_blob.create(spatial.Width, spatial.Height, spatial.Depth, 1, sizeof(float), allocator);
        const int output_status = ctresample_check_output(output_blob);
        if (output_status != 0)
            return output_status;

        const int ret = ctresample_cuda(input_blob, output_blob, spacing, spatial,
            dynamic_params ? ctresample_param_data(input_blobs[1]) : nullptr, cmd, opt);
        return ctresample_finish_forward(ret, output_blob);
    }

} // namespace ncnn

#endif // NCNN_CUDA
