// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "memorydata_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    MemoryData_cuda::MemoryData_cuda()
        : floating_model(false)
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_int8_storage = true;
    }

    int MemoryData_cuda::load_param(const ParamDict& pd)
    {
        const int ret = MemoryData::load_param(pd);
        // Unannotated raw words are also used for int32 indices and shape tensors.
        floating_model = load_type == 0 || (load_type == 1 && pd.type(21) != 0);
        return ret;
    }

    int MemoryData_cuda::load_model(const ModelBin& mb)
    {
        data_gpu.release();
        const int ret = MemoryData::load_model(mb);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA MemoryData load_model failed ret=%d", ret);
            return ret;
        }

        return 0;
    }

    int MemoryData_cuda::upload_model(CudaTransfer& cmd, const Option& opt)
    {
        if (data.empty() || data.elempack != 1 || (data.elemsize != 1u && data.elemsize != 2u && data.elemsize != 4u))
        {
            NCNN_LOGE("  *  CUDA MemoryData upload_model failed dims=%d elemsize=%zu elempack=%d", data.dims, data.elemsize, data.elempack);
            return -100;
        }

        // Preserve raw integer tensors and the shape of every model constant.
        Option opt_upload = opt;
        const bool convert = opt.use_cuda && w != 0 && floating_model;
        opt_upload.use_bf16_storage = convert && opt.use_bf16_storage;
        opt_upload.use_fp16_storage = convert && !opt.use_packing_layout && opt.use_fp16_storage;
        cmd.record_upload(data, data_gpu, opt_upload, false);
        if (data_gpu.empty())
        {
            NCNN_LOGE("  *  CUDA MemoryData upload_model failed  data upload failed");
            return -100;
        }
        return 0;
    }

    int MemoryData_cuda::forward(const std::vector<CudaMat>& /*input_blobs*/, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA MemoryData forward  w=%d,h=%d,d=%d,c=%d,dims=%d load_type=%d", data_gpu.w, data_gpu.h, data_gpu.d, data_gpu.c, data_gpu.dims, load_type);

        if (output_blobs.empty())
        {
            NCNN_LOGE("  *  CUDA MemoryData forward failed  output_blob is missing");
            return -100;
        }
        if (data_gpu.empty() || data_gpu.gpu_data == 0)
        {
            NCNN_LOGE("  *  CUDA MemoryData forward failed  data_gpu is empty");
            return -100;
        }

        CudaMat& output_blob = output_blobs[0];
        // Recording pins a fixed output once. Any additional owner still needs an independent copy.
        const int refs = output_blob.refcount ? NCNN_XADD(output_blob.refcount, 0) : 0;
        const bool reusable = refs == 1 || (refs == 2 && cmd.is_graph_binding(output_blob));
        if (output_blob.empty() || output_blob.gpu_data == data_gpu.gpu_data
            || !reusable
            || output_blob.allocator != opt.blob_cudaallocator || output_blob.dims != data_gpu.dims
            || output_blob.w != data_gpu.w || output_blob.h != data_gpu.h || output_blob.d != data_gpu.d
            || output_blob.c != data_gpu.c || output_blob.elemsize != data_gpu.elemsize || output_blob.cstep != data_gpu.cstep)
        {
            output_blob.release();
            output_blob.create_like(data_gpu, opt.blob_cudaallocator);
        }
        if (output_blob.empty())
        {
            NCNN_LOGE("  *  CUDA MemoryData forward failed  output allocation failed");
            return -100;
        }

        const int ret = memorydata_cuda(data_gpu, output_blob, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA MemoryData forward failed  memorydata_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob[0] w=%d,h=%d,d=%d,c=%d,dims=%d", output_blobs[0].w, output_blobs[0].h, output_blobs[0].d, output_blobs[0].c, output_blobs[0].dims);
        NCNN_LOGE("  *  CUDA MemoryData forward done");

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
