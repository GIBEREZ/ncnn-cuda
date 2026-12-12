// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "matmul_cuda.h"

#if NCNN_CUDA

#include <limits.h>

namespace ncnn {

    MatMul_cuda::MatMul_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    // CudaMat::total() and the kernels use int element offsets. Verify
    // padded channels as well as the last logical element of each view.
    static bool matmul_valid_layout(const CudaMat& m)
    {
        if (m.empty() || !m.gpu_data || !m.elemsize || m.dims < 1 || m.dims > 4 || m.w <= 0 || m.h <= 0 || m.d <= 0 || m.c <= 0)
            return false;
        if ((m.dims == 1 && m.h != 1) || (m.dims < 3 && m.c != 1) || (m.dims < 4 && m.d != 1))
            return false;
        if (m.w > INT_MAX / m.h / m.d || m.cstep > (size_t)INT_MAX / m.c)
            return false;

        const size_t plane = (size_t)m.w * m.h * m.d;
        return (m.c == 1 || m.cstep >= plane) && (m.c - 1) * m.cstep + plane <= m.alloc_bytes / m.elemsize;
    }

    int MatMul_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA MatMul forward  transB=%d", transB);

        if (input_blobs.size() != 2 || output_blobs.empty())
        {
            MATMUL_CUDA_ERROR("  *  CUDA MatMul forward failed  expected two inputs and an output slot");
            return -1;
        }

        const CudaMat& A = input_blobs[0];
        const CudaMat& B = input_blobs[1];
        if (!matmul_valid_layout(A) || !matmul_valid_layout(B))
        {
            MATMUL_CUDA_ERROR("  *  CUDA MatMul forward failed  empty input or invalid 1D to 4D shape, stride or allocation size");
            return -1;
        }

        const size_t elemsize = A.elemsize;
        if (elemsize != B.elemsize || (elemsize != 4u && !(elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage))))
        {
            MATMUL_CUDA_ERROR("  *  CUDA MatMul forward failed  incompatible storage A=%zu B=%zu fp16=%d bf16=%d",
                              elemsize, B.elemsize, opt.use_fp16_storage, opt.use_bf16_storage);
            return -1;
        }

        // A 3D tensor's channel axis lines up with depth in a 4D product.
        const int ad = A.dims == 3 ? A.c : A.d;
        const int bd = B.dims == 3 ? B.c : B.d;
        const int ac = A.dims == 4 ? A.c : 1;
        const int bc = B.dims == 4 ? B.c : 1;
        const bool transpose = B.dims == 1 || transB != 0;
        const int K = transpose ? B.w : B.h;
        if (A.w != K || (ad != bd && ad != 1 && bd != 1) || (ac != bc && ac != 1 && bc != 1))
        {
            MATMUL_CUDA_ERROR("  *  CUDA MatMul forward failed  incompatible dimensions K=%d/%d depth=%d/%d channels=%d/%d",
                              A.w, K, ad, bd, ac, bc);
            return -1;
        }

        const int M = A.h;
        const int N = transpose ? B.h : B.w;
        const int depth = ad > bd ? ad : bd;
        const int channels = ac > bc ? ac : bc;
        const int rank = A.dims > B.dims ? A.dims : B.dims;
        if (M > INT_MAX / N / depth / channels)
        {
            MATMUL_CUDA_ERROR("  *  CUDA MatMul forward failed  output exceeds CudaMat element limit M=%d N=%d depth=%d channels=%d",
                              M, N, depth, channels);
            return -100;
        }

        CudaMat output_blob;
        if (A.dims == 1 || B.dims == 1)
        {
            // Elide the implicit row or column of a vector, including the scalar dot product.
            if (rank <= 2)
                output_blob.create(M * N, elemsize, opt.blob_cudaallocator);
            else if (rank == 3)
                output_blob.create(M * N, depth, elemsize, opt.blob_cudaallocator);
            else
                output_blob.create(M * N, depth, channels, elemsize, opt.blob_cudaallocator);
        }
        else if (rank == 2)
            output_blob.create(N, M, elemsize, opt.blob_cudaallocator);
        else if (rank == 3)
            output_blob.create(N, M, depth, elemsize, opt.blob_cudaallocator);
        else
            output_blob.create(N, M, depth, channels, elemsize, opt.blob_cudaallocator);

        if (output_blob.empty() || !output_blob.gpu_data)
        {
            MATMUL_CUDA_ERROR("  *  CUDA MatMul forward failed  output allocation failed M=%d N=%d depth=%d channels=%d", M, N, depth, channels);
            return -100;
        }

        const int ret = matmul_cuda(A, B, output_blob, N, depth, channels, transpose, opt);
        if (ret != 0)
        {
            MATMUL_CUDA_ERROR("  *  CUDA MatMul forward failed  matmul_cuda returned %d", ret);
            return ret;
        }

        output_blobs[0] = output_blob;
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA MatMul forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
