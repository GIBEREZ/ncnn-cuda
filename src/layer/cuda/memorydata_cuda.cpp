// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "memorydata_cuda.h"

namespace ncnn {

MemoryData_cuda::MemoryData_cuda()
{
    support_cuda = true;
}

int MemoryData_cuda::load_param(const ParamDict& pd)
{
    return MemoryData::load_param(pd);
}

int MemoryData_cuda::load_model(const ModelBin& mb)
{
    data_gpu.release();

    int ret = MemoryData::load_model(mb);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA MemoryData load_model failed ret=%d", ret);
        return ret;
    }

    return upload_model(Option());
}

int MemoryData_cuda::upload_model(const Option& /*opt*/)
{
    if (!data_gpu.empty())
    {
        return 0;
    }

    if (data.empty())
    {
        NCNN_LOGE("  *  CUDA MemoryData upload_model failed data is empty");
        return -100;
    }

    if (data.elemsize != 1u && data.elemsize != 2u && data.elemsize != 4u)
    {
        NCNN_LOGE("  *  CUDA MemoryData upload_model failed unsupported elemsize=%zu", data.elemsize);
        return -1;
    }

    int ret = memorydata_cuda_upload(data, data_gpu);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA MemoryData upload_model failed ret=%d", ret);
        return ret;
    }

    return 0;
}

int MemoryData_cuda::forward(const std::vector<CudaMat>& /*bottom_blobs*/, std::vector<CudaMat>& top_blobs, const Option& /*opt*/) const
{
    if (top_blobs.empty())
    {
        NCNN_LOGE("  *  CUDA MemoryData forward failed output_blob is missing");
        return -100;
    }
    if (data_gpu.empty() || data_gpu.gpu_data == 0)
    {
        NCNN_LOGE("  *  CUDA MemoryData forward failed data_gpu is empty");
        return -100;
    }

#ifndef NDEBUG
    NCNN_LOGE("  *  Running CUDA MemoryData forward  w=%d,h=%d,d=%d,c=%d,dims=%d load_type=%d", data_gpu.w, data_gpu.h, data_gpu.d, data_gpu.c, data_gpu.dims, load_type);
#endif

    int ret = memorydata_cuda_forward(data_gpu, top_blobs[0]);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA MemoryData forward failed ret=%d", ret);
        return ret;
    }

#ifndef NDEBUG
    const CudaMat& output_blob = top_blobs[0];
    NCNN_LOGE("  *  forward output_blob[0] w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
    NCNN_LOGE("  *  CUDA MemoryData forward done");
#endif

    return 0;
}

} // namespace ncnn
