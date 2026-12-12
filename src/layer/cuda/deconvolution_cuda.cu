// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "deconvolution_cuda.h"

#if NCNN_CUDA

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <climits>

namespace ncnn {

namespace {

// NCNN scalar BF16 rounds halfway values away from zero.
struct BFloat16
{
    unsigned short bits;
    __device__ operator float() const { return __uint_as_float((unsigned int)bits << 16); }
};

template<typename T>
__device__ T encode(float x)
{
    return static_cast<T>(x);
}

// Match the pack1 scalar CPU conversion, including halfway values and underflow.
template<>
__device__ __half encode(float x)
{
    const unsigned int bits = __float_as_uint(x);
    const unsigned int sign = (bits >> 16) & 0x8000u;
    const unsigned int exponent = (bits >> 23) & 255u;
    const unsigned int mantissa = bits & 0x7fffffu;
    if (exponent < 113u) return __ushort_as_half(sign);
    if (exponent >= 143u)
        return __ushort_as_half(sign | (exponent == 255u && mantissa ? 0x7e00u : 0x7c00u));
    return __ushort_as_half(sign | (((exponent - 112u) << 10) + ((mantissa + 0x1000u) >> 13)));
}

template<>
__device__ BFloat16 encode(float x)
{
    return BFloat16{(unsigned short)((__float_as_uint(x) + 0x8000u) >> 16)};
}

template<typename T>
__device__ float product(T x, T y, bool)
{
    return (float)x * (float)y;
}

template<>
__device__ float product(__half x, __half y, bool half_arithmetic)
{
#if __CUDA_ARCH__ >= 530
    if (half_arithmetic)
        return __half2float(__hmul(x, y));
#endif
    return __half2float(x) * __half2float(y);
}

template<typename T>
__global__ void deconvolution_pack_model16_kernel(const float* src, T* dst, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i] = encode<T>(src[i]);
}

static int pack_model_blob(const CudaMat& src, CudaMat& dst, bool bf16)
{
    if (!dst.empty()) return 0;
    CudaMat packed(src.w, (size_t)2u);
    if (src.empty() || packed.empty())
    {
        return deconvolution_cuda_error(-100, "packed model allocation");
    }
    const float* data = static_cast<const float*>(src.gpu_data);
    const int blocks = (src.w - 1) / 256 + 1;
    if (bf16)
        deconvolution_pack_model16_kernel<<<blocks, 256>>>(data, static_cast<BFloat16*>(packed.gpu_data), src.w);
    else
        deconvolution_pack_model16_kernel<<<blocks, 256>>>(data, static_cast<__half*>(packed.gpu_data), src.w);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        return deconvolution_cuda_error(-1, cudaGetErrorString(err));
    }
    dst = packed;
    return 0;
}

} // namespace

int Deconvolution_cuda::prepare_model16(bool bf16) const
{
    std::lock_guard<std::mutex> lock(weight_mutex);
    const int slot = bf16 ? 1 : 0;
    int ret = pack_model_blob(weight_blob, weight16[slot], bf16);
    if (ret || !bias_term) return ret;
    return pack_model_blob(bias_blob, bias16[slot], bf16);
}

static __device__ __forceinline__ float deconvolution_cuda_activation(float v, int activation_type, float param0, float param1)
{
    if (activation_type == 1)
    {
        v = fmaxf(v, 0.f);
    }
    else if (activation_type == 2)
    {
        v = v > 0.f ? v : v * param0;
    }
    else if (activation_type == 3)
    {
        v = fminf(fmaxf(v, param0), param1);
    }
    else if (activation_type == 4)
    {
        v = fminf(fmaxf(v, -88.3762626647949f), 88.3762626647949f);
        v = 1.f / (1.f + expf(-v));
    }
    else if (activation_type == 5)
    {
        v = v * tanhf(logf(expf(v) + 1.f));
    }
    else if (activation_type == 6)
    {
        const float lower = -param1 / param0;
        const float upper = (1.f / param0) + lower;
        if (v < lower)
            v = 0.f;
        else if (v <= upper)
            v = v * (v * param0 + param1);
    }

    return v;
}

struct DeconvolutionCudaShape
{
    int raw_w;
    int raw_h;
    int out_w;
    int out_h;
    int crop_left;
    int crop_top;
};

static int deconvolution_cuda_compute_shape(
    int w, int h, int kernel_w, int kernel_h, int dilation_w, int dilation_h,
    int stride_w, int stride_h,
    int pad_left, int pad_right, int pad_top, int pad_bottom,
    int output_pad_right, int output_pad_bottom, int output_w, int output_h,
    DeconvolutionCudaShape& shape)
{
    const int kernel_extent_w = dilation_w * (kernel_w - 1) + 1;
    const int kernel_extent_h = dilation_h * (kernel_h - 1) + 1;

    shape.raw_w = (w - 1) * stride_w + kernel_extent_w + output_pad_right;
    shape.raw_h = (h - 1) * stride_h + kernel_extent_h + output_pad_bottom;
    shape.out_w = shape.raw_w;
    shape.out_h = shape.raw_h;
    shape.crop_left = 0;
    shape.crop_top = 0;

    if (pad_left > 0 || pad_right > 0 || pad_top > 0 || pad_bottom > 0)
    {
        shape.out_w = shape.raw_w - pad_left - pad_right;
        shape.out_h = shape.raw_h - pad_top - pad_bottom;
        shape.crop_left = pad_left;
        shape.crop_top = pad_top;
    }
    else if (output_w > 0 && output_h > 0)
    {
        const int wcut = shape.raw_w - output_w;
        const int hcut = shape.raw_h - output_h;

        shape.out_w = output_w;
        shape.out_h = output_h;
        if (pad_left == -233 || pad_right == -233 || pad_top == -233 || pad_bottom == -233)
        {
            shape.crop_left = wcut / 2;
            shape.crop_top = hcut / 2;
        }
        else if (pad_left == -234 || pad_right == -234 || pad_top == -234 || pad_bottom == -234)
        {
            shape.crop_left = wcut - wcut / 2;
            shape.crop_top = hcut - hcut / 2;
        }
    }

    return shape.out_w > 0 && shape.out_h > 0 ? 0 : -100;
}

// A small channel reduction fits in one thread. Fusing the dot product with
// the border checks avoids staging a GEMM workspace for these small images.
static __global__ void deconvolution_direct3x3_kernel(const float* input, const float* weights, const float* bias,
                                                float* output, int w, int h, int inch, size_t in_step, int outw,
                                                int outh, size_t out_step, int outch, int left, int top,
                                                int activation, float param0, float param1)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int spatial = outw * outh;
    if (i >= spatial * outch) return;
    const int oc = i / spatial;
    const int pos = i - oc * spatial;
    const int y = pos / outw;
    const int x = pos - y * outw;
    float sum = bias ? bias[oc] : 0.f;
    #pragma unroll
    for (int ky = 0; ky < 3; ky++)
    {
        int sy = y + top - ky;
        if ((unsigned)sy >= (unsigned)h) continue;
        #pragma unroll
        for (int kx = 0; kx < 3; kx++)
        {
            int sx = x + left - kx;
            if ((unsigned)sx >= (unsigned)w) continue;
            const float* in = input + sy * w + sx;
            const float* k = weights + ((oc * 3 + ky) * 3 + kx) * inch;
            for (int q = 0; q < inch; q++)
                sum += in[(size_t)q * in_step] * k[q];
        }
    }
    output[oc * out_step + pos] = deconvolution_cuda_activation(sum, activation, param0, param1);
}

template<typename T>
__global__ void deconvolution_col2im_kernel(
    const float* col,
    const T* bias,
    T* output,
    int inch,
    int h,
    int w,
    int outh,
    int outw,
    size_t out_cstep,
    int num_output,
    int kernel_w,
    int kernel_h,
    int dilation_w,
    int dilation_h,
    int stride_w,
    int stride_h,
    int crop_left,
    int crop_top,
    int bias_term,
    int activation_type,
    float act_param0,
    float act_param1)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int spatial_size = outw * outh;
    const int total = num_output * spatial_size;
    if (index >= total)
        return;

    const int oc = index / spatial_size;
    const int spatial = index - oc * spatial_size;
    const int oy = spatial / outw;
    const int ox = spatial - oy * outw;

    float sum = bias_term ? (float)bias[oc] : 0.f;
    const int raw_y = oy + crop_top;
    const int raw_x = ox + crop_left;
    const int maxk = kernel_w * kernel_h;
    const int n = h * w;
    if (kernel_w == 3 && kernel_h == 3 && stride_w == 1 && stride_h == 1)
    {
        #pragma unroll
        for (int ky = 0; ky < 3; ky++)
        {
            const int sy = raw_y - ky * dilation_h;
            if ((unsigned)sy >= (unsigned)h) continue;
            #pragma unroll
            for (int kx = 0; kx < 3; kx++)
            {
                const int sx = raw_x - kx * dilation_w;
                if ((unsigned)sx < (unsigned)w)
                    sum += col[((oc * 3 + ky) * 3 + kx) * n + sy * w + sx];
            }
        }
        output[(size_t)oc * out_cstep + spatial] = encode<T>(deconvolution_cuda_activation(sum, activation_type, act_param0, act_param1));
        return;
    }
    for (int ky = 0; ky < kernel_h; ky++)
    {
        const int sy_dilated = raw_y - ky * dilation_h;
        if (sy_dilated < 0)
            break;
        if (sy_dilated % stride_h != 0)
            continue;

        const int sy = sy_dilated / stride_h;
        if (sy >= h)
            continue;

        for (int kx = 0; kx < kernel_w; kx++)
        {
            const int sx_dilated = raw_x - kx * dilation_w;
            if (sx_dilated < 0)
                break;
            if (sx_dilated % stride_w != 0)
                continue;

            const int sx = sx_dilated / stride_w;
            if (sx >= w)
                continue;

            const int col_offset = (oc * maxk + ky * kernel_w + kx) * n + sy * w + sx;
            sum += col[col_offset];
        }
    }

    output[(size_t)oc * out_cstep + spatial] = encode<T>(deconvolution_cuda_activation(sum, activation_type, act_param0, act_param1));
}

template<typename T, bool Transposed>
__global__ void deconvolution_dynamic_kernel(
    const T* input,
    const T* weight,
    const T* bias,
    T* output,
    size_t in_cstep,
    size_t weight_cstep,
    size_t out_cstep,
    int inch,
    int h,
    int w,
    int outh,
    int outw,
    int num_output,
    int kernel_w,
    int kernel_h,
    int dilation_w,
    int dilation_h,
    int stride_w,
    int stride_h,
    int crop_left,
    int crop_top,
    int bias_term,
    int activation_type,
    float act_param0,
    float act_param1, bool half_arithmetic)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int spatial_size = outw * outh;
    const int total = num_output * spatial_size;
    if (index >= total)
        return;

    const int oc = index / spatial_size;
    const int spatial = index - oc * spatial_size;
    const int oy = spatial / outw;
    const int ox = spatial - oy * outw;
    const int raw_y = oy + crop_top;
    const int raw_x = ox + crop_left;
    const int maxk = kernel_w * kernel_h;

    float sum = bias_term ? (float)bias[oc] : 0.f;
    for (int q = 0; q < inch; q++)
    {
        const T* inptr = input + (size_t)q * in_cstep;
        const T* kptr = Transposed ? weight + (size_t)oc * maxk * inch + q
                                   : weight + (size_t)q * weight_cstep + (size_t)oc * maxk;

        for (int ky = 0; ky < kernel_h; ky++)
        {
            const int sy_dilated = raw_y - ky * dilation_h;
            if (sy_dilated < 0)
                break;
            if (sy_dilated % stride_h != 0)
                continue;

            const int sy = sy_dilated / stride_h;
            if (sy >= h)
                continue;

            for (int kx = 0; kx < kernel_w; kx++)
            {
                const int sx_dilated = raw_x - kx * dilation_w;
                if (sx_dilated < 0)
                    break;
                if (sx_dilated % stride_w != 0)
                    continue;

                const int sx = sx_dilated / stride_w;
                if (sx >= w)
                    continue;

                const int k = ky * kernel_w + kx;
                sum += product(inptr[sy * w + sx], kptr[Transposed ? (size_t)k * inch : k], half_arithmetic);
            }
        }
    }

    output[(size_t)oc * out_cstep + spatial] = encode<T>(deconvolution_cuda_activation(sum, activation_type, act_param0, act_param1));
}

void* deconvolution_cuda_create_cublas_handle()
{
    if (cudaSetDevice(0) != cudaSuccess)
        return 0;

    cublasHandle_t handle = 0;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS)
        return 0;
    if (cublasSetStream(handle, 0) != CUBLAS_STATUS_SUCCESS)
    {
        cublasDestroy(handle);
        return 0;
    }
    return (void*)handle;
}

void deconvolution_cuda_destroy_cublas_handle(void* handle)
{
    if (handle)
        cublasDestroy((cublasHandle_t)handle);
}

static int deconvolution_cuda_prepare_output(const CudaMat& input_blob, CudaMat& output_blob,
                                            const DeconvolutionCudaShape& shape, int outch, const Option& opt)
{
    if (&input_blob == &output_blob)
        return deconvolution_cuda_error(-100, "input and output must be separate tensors");

    if (output_blob.empty() || output_blob.dims != 3 || output_blob.w != shape.out_w || output_blob.h != shape.out_h ||
        output_blob.d != 1 || output_blob.c != outch || output_blob.elemsize != input_blob.elemsize ||
        output_blob.allocator != opt.blob_cudaallocator || output_blob.gpu_data == input_blob.gpu_data ||
        !output_blob.refcount || NCNN_XADD(output_blob.refcount, 0) != 1)
    {
        output_blob.create(shape.out_w, shape.out_h, outch, input_blob.elemsize, opt.blob_cudaallocator);
        if (output_blob.empty())
            return deconvolution_cuda_error(-100, "output allocation failed");
    }

    return 0;
}

int Deconvolution_cuda::deconvolution_cuda(
    const CudaMat& input_blob,
    const CudaMat& weight_blob,
    const CudaMat& bias_blob,
    int inch,
    CudaMat& output_blob, const Option& opt) const
{
    if (input_blob.dims != 2 && input_blob.dims != 3)
        return deconvolution_cuda_error(-100, "unsupported input dimensions");
    const size_t bytes = input_blob.elemsize;
    if (weight_blob.elemsize != bytes || (bias_term && bias_blob.elemsize != bytes))
        return -100;

    const int w = input_blob.w;
    const int h = input_blob.h;
    const int maxk = kernel_w * kernel_h;
    const int n = w * h;
    const int m = maxk * num_output;
    if (w <= 0 || h <= 0 || inch <= 0 || n <= 0 || m <= 0)
        return -100;
    if ((size_t)n * m > (size_t)INT_MAX)
        return -100;

    DeconvolutionCudaShape shape;
    int ret = deconvolution_cuda_compute_shape(
                  w, h, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h,
                  pad_left, pad_right, pad_top, pad_bottom,
                  output_pad_right, output_pad_bottom, output_w, output_h, shape);
    if (ret != 0)
        return ret;

    ret = deconvolution_cuda_prepare_output(input_blob, output_blob, shape, num_output, opt);
    if (ret != 0)
        return ret;

    float act_param0 = 0.f;
    float act_param1 = 0.f;
    if (activation_type == 2 || activation_type == 3 || activation_type == 6)
        act_param0 = activation_params[0];
    if (activation_type == 3 || activation_type == 6)
        act_param1 = activation_params[1];

    const int total = num_output * shape.out_w * shape.out_h;
    const int threads_per_block = 256;
    const int blocks_per_grid = (total - 1) / threads_per_block + 1;
    if (bytes == 4u && inch <= 16 && kernel_w == 3 && kernel_h == 3 && stride_w == 1 && stride_h == 1 &&
        dilation_w == 1 && dilation_h == 1 && total <= 8192)
    {
        deconvolution_direct3x3_kernel<<<blocks_per_grid, threads_per_block>>>(static_cast<const float*>(input_blob.gpu_data),
            static_cast<const float*>(weight_blob.gpu_data), bias_term ? static_cast<const float*>(bias_blob.gpu_data) : 0,
            static_cast<float*>(output_blob.gpu_data), w, h, inch, input_blob.cstep, shape.out_w, shape.out_h,
            output_blob.cstep, num_output, shape.crop_left, shape.crop_top, activation_type, act_param0, act_param1);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : deconvolution_cuda_error(-1, cudaGetErrorString(err));
    }

    // Serialize the shared cuBLAS handle and unpooled scratch. A caller's
    // workspace pool may expire after forward, so release its buffer on the
    // same legacy stream after GEMM and col2im have been submitted.
    std::lock_guard<std::mutex> lock(weight_mutex);
    CudaMat local_col;
    CudaMat& columns = opt.workspace_cudaallocator ? local_col : col_blob;
    const int col_size = n * m;
    if (columns.empty() || columns.w != col_size || columns.elemsize != sizeof(float))
    {
        columns.create(col_size, sizeof(float), opt.workspace_cudaallocator);
        if (columns.empty())
            return deconvolution_cuda_error(-100, "GEMM workspace allocation failed");
    }

    const float alpha = 1.f;
    const float beta = 0.f;
    cublasStatus_t status;
    if (bytes == 2u)
    {
        const cudaDataType_t data_type = opt.use_bf16_storage ? CUDA_R_16BF : CUDA_R_16F;
        // An exact widening product and FP32 accumulator preserve the overlap sum.
        // Pedantic mode excludes reduced-precision reductions with arithmetic disabled.
        const cublasComputeType_t compute = opt.use_fp16_arithmetic && !opt.use_bf16_storage
                                          ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_PEDANTIC;
        status = cublasGemmEx((cublasHandle_t)cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                              n, m, inch, &alpha, input_blob.gpu_data, data_type, (int)input_blob.cstep,
                              weight_blob.gpu_data, data_type, inch, &beta, columns.gpu_data, CUDA_R_32F,
                              n, compute, CUBLAS_GEMM_DEFAULT);
    }
    else
    {
        status = cublasSgemm((cublasHandle_t)cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                             n, m, inch, &alpha, static_cast<const float*>(input_blob.gpu_data),
                             (int)input_blob.cstep, static_cast<const float*>(weight_blob.gpu_data),
                             inch, &beta, static_cast<float*>(columns.gpu_data), n);
    }
    // Some CUDA devices do not implement the requested mixed-precision GEMM.
    const bool direct = bytes == 2u && (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_ARCH_MISMATCH);
    if (status != CUBLAS_STATUS_SUCCESS && !direct)
    {
        NCNN_LOGE("  *  CUDA Deconvolution forward failed  cuBLAS status %d", (int)status);
        return -1;
    }

    auto launch = [&](auto type) {
        using T = decltype(type);
        if (direct)
        {
            deconvolution_dynamic_kernel<T, true><<<blocks_per_grid, threads_per_block>>>(
                static_cast<const T*>(input_blob.gpu_data), static_cast<const T*>(weight_blob.gpu_data),
                static_cast<const T*>(bias_blob.gpu_data), static_cast<T*>(output_blob.gpu_data),
                input_blob.cstep, 0, output_blob.cstep, inch, h, w, shape.out_h, shape.out_w, num_output,
                kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h, shape.crop_left, shape.crop_top,
                bias_term, activation_type, act_param0, act_param1, false);
            return;
        }
        deconvolution_col2im_kernel<<<blocks_per_grid, threads_per_block>>>(
            static_cast<const float*>(columns.gpu_data),
            bias_term ? static_cast<const T*>(bias_blob.gpu_data) : 0,
            static_cast<T*>(output_blob.gpu_data),
            inch,
            h,
            w,
            shape.out_h,
            shape.out_w,
            output_blob.cstep,
            num_output,
            kernel_w,
            kernel_h,
            dilation_w,
            dilation_h,
            stride_w,
            stride_h,
            shape.crop_left,
            shape.crop_top,
            bias_term,
            activation_type,
            act_param0,
            act_param1);
    };
    if (bytes == 4u)
        launch(float{});
    else if (opt.use_bf16_storage)
        launch(BFloat16{});
    else
        launch(__half{});

    const cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess) return 0;
    return deconvolution_cuda_error(-1, cudaGetErrorString(err));
}

int Deconvolution_cuda::deconvolution_cuda_dynamic(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const
{
    if (input_blobs.size() < 2 || (bias_term && input_blobs.size() < 3))
        return deconvolution_cuda_error(-100, "missing dynamic weights or bias");

    const CudaMat& input_blob = input_blobs[0];
    const CudaMat& weight = input_blobs[1];
    const size_t bytes = input_blob.elemsize;
    if ((input_blob.dims != 2 && input_blob.dims != 3) ||
        (bytes != 4u && !(bytes == 2u && (opt.use_fp16_storage || opt.use_bf16_storage))))
        return -100;
    if (weight.dims != 4 || weight.elemsize != bytes)
        return -100;
    if (bias_term && (input_blobs[2].dims != 1 || input_blobs[2].w != weight.d || input_blobs[2].elemsize != bytes))
        return -100;

    const int w = input_blob.w;
    const int h = input_blob.h;
    const int inch = input_blob.dims == 3 ? input_blob.c : 1;
    const int outch = weight.d;
    const int kernel_h = weight.h;
    const int kernel_w = weight.w;
    if (weight.c != inch || outch <= 0 || kernel_w <= 0 || kernel_h <= 0)
        return -100;

    DeconvolutionCudaShape shape;
    int ret = deconvolution_cuda_compute_shape(
                  w, h, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h,
                  pad_left, pad_right, pad_top, pad_bottom,
                  output_pad_right, output_pad_bottom, output_w, output_h, shape);
    if (ret != 0)
        return ret;

    if (&input_blobs == &output_blobs)
        return deconvolution_cuda_error(-100, "dynamic inputs and outputs must be separate vectors");

    output_blobs.resize(1);
    CudaMat& output_blob = output_blobs[0];
    ret = deconvolution_cuda_prepare_output(input_blob, output_blob, shape, outch, opt);
    if (ret != 0)
        return ret;

    float act_param0 = 0.f;
    float act_param1 = 0.f;
    if (activation_type == 2 || activation_type == 3 || activation_type == 6)
        act_param0 = activation_params[0];
    if (activation_type == 3 || activation_type == 6)
        act_param1 = activation_params[1];

    const int total = outch * shape.out_w * shape.out_h;
    const int threads_per_block = 256;
    const int blocks_per_grid = (total - 1) / threads_per_block + 1;
    auto launch = [&](auto type) {
        using T = decltype(type);
        deconvolution_dynamic_kernel<T, false><<<blocks_per_grid, threads_per_block>>>(
            static_cast<const T*>(input_blob.gpu_data),
            static_cast<const T*>(weight.gpu_data),
            bias_term ? static_cast<const T*>(input_blobs[2].gpu_data) : 0,
            static_cast<T*>(output_blob.gpu_data),
            input_blob.cstep,
            weight.cstep,
            output_blob.cstep,
            inch,
            h,
            w,
            shape.out_h,
            shape.out_w,
            outch,
            kernel_w,
            kernel_h,
            dilation_w,
            dilation_h,
            stride_w,
            stride_h,
            shape.crop_left,
            shape.crop_top,
            bias_term,
            activation_type,
            act_param0,
            act_param1, opt.use_fp16_arithmetic);

    };
    if (bytes == 4u)
        launch(float{});
    else if (opt.use_bf16_storage)
        launch(BFloat16{});
    else
        launch(__half{});

    const cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess) return 0;
    return deconvolution_cuda_error(-1, cudaGetErrorString(err));
}

} // namespace ncnn

#endif // NCNN_CUDA
