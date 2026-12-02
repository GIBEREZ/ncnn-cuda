// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "binaryop_cuda.h"

#if NCNN_CUDA

namespace ncnn {

BinaryOp_cuda::BinaryOp_cuda()
{
    one_blob_only = false;
    support_inplace = false;
    support_cuda = false;
}

int BinaryOp_cuda::load_param(const ParamDict& pd)
{
    op_type = pd.get(0, 0);
    with_scalar = pd.get(1, 0);
    b = pd.get(2, 0.f);

    one_blob_only = with_scalar != 0;
    support_cuda = op_type == Operation_ADD;
    support_inplace = support_cuda && with_scalar != 0;

    return 0;
}

int BinaryOp_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& /*opt*/) const
{
    if (op_type != Operation_ADD || !with_scalar)
        return -100;

    if (output_blob.empty() || output_blob.dims != input_blob.dims || output_blob.w != input_blob.w || output_blob.h != input_blob.h || output_blob.d != input_blob.d || output_blob.c != input_blob.c || output_blob.elemsize != input_blob.elemsize || output_blob.gpu_data == input_blob.gpu_data)
    {
        CudaMat output;
        output.create_like(input_blob);
        if (output.empty())
            return -100;
        output_blob = output;
    }

    const size_t bytes = (size_t)input_blob.total() * input_blob.elemsize;
    if (cudaMemcpyAsync(output_blob.gpu_data, input_blob.gpu_data, bytes, cudaMemcpyDeviceToDevice) != cudaSuccess)
        return -1;

    return binaryop_add_scalar_cuda(output_blob, b);
}

int BinaryOp_cuda::forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& /*opt*/) const
{
    if (op_type != Operation_ADD || with_scalar || bottom_blobs.size() != 2)
        return -100;

    top_blobs.resize(1);
    return binaryop_add_cuda(bottom_blobs[0], bottom_blobs[1], top_blobs[0]);
}

int BinaryOp_cuda::forward_inplace(CudaMat& bottom_top_blob, const Option& /*opt*/) const
{
    if (op_type != Operation_ADD || !with_scalar)
        return -100;

    return binaryop_add_scalar_cuda(bottom_top_blob, b);
}

int BinaryOp_cuda::forward_inplace(std::vector<CudaMat>& bottom_top_blobs, const Option& opt) const
{
    if (bottom_top_blobs.size() != 1)
        return -100;

    return forward_inplace(bottom_top_blobs[0], opt);
}

} // namespace ncnn

#endif // NCNN_CUDA
