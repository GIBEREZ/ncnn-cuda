// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "memorydata_cuda.h"

#if NCNN_CUDA
namespace ncnn {

    MemoryData_cuda::MemoryData_cuda()
        : uploaded_storage(Native), floating_model(false)
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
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
        uploaded_storage = Native;
        const int ret = MemoryData::load_model(mb);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA MemoryData load_model failed ret=%d", ret);
            return ret;
        }

        // Keep load_model + forward usable without a pipeline, in the model's native format.
        return upload_model(Option());
    }

    int MemoryData_cuda::create_pipeline(const Option& opt)
    {
        return upload_model(opt);
    }

    int MemoryData_cuda::upload_model(const Option& opt)
    {
        if (data.empty() || data.elempack != 1 || (data.elemsize != 1u && data.elemsize != 2u && data.elemsize != 4u))
        {
            NCNN_LOGE("  *  CUDA MemoryData upload_model failed dims=%d elemsize=%zu elempack=%d", data.dims, data.elemsize, data.elempack);
            return -100;
        }

        Storage storage = Native;
        if (opt.use_cuda && w != 0 && floating_model && data.elemsize == 4u)
        {
            if (opt.use_bf16_storage)
                storage = BFloat16;
            // use_fp16_storage is true in a default Option. This zero-input layer
            // has no typed activation, so enable its FP16 output in explicit pack1 mode.
            else if (!opt.use_packing_layout && opt.use_fp16_storage)
                storage = Float16;
        }
        if (!data_gpu.empty() && storage == uploaded_storage)
            return 0;

        Mat stored;
        if (storage == BFloat16)
            cast_float32_to_bfloat16(data, stored, opt);
        else if (storage == Float16)
            cast_float32_to_float16(data, stored, opt);
        else
            stored = data;
        if (stored.empty())
        {
            NCNN_LOGE("  *  CUDA MemoryData upload_model failed to allocate converted weights");
            return -100;
        }

        CudaMat uploaded;
        const int ret = memorydata_cuda_upload(stored, uploaded);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA MemoryData upload_model failed ret=%d", ret);
            return ret;
        }
        data_gpu = uploaded;
        uploaded_storage = storage;
        return 0;
    }

    int MemoryData_cuda::forward(const std::vector<CudaMat>& /*input_blobs*/, std::vector<CudaMat>& output_blobs, const Option& /*opt*/) const
    {
#ifndef NDEBUG
        NCNN_LOGE("  *  Running CUDA MemoryData forward  w=%d,h=%d,d=%d,c=%d,dims=%d load_type=%d", data_gpu.w, data_gpu.h, data_gpu.d, data_gpu.c, data_gpu.dims, load_type);
#endif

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

        int ret = memorydata_cuda(data_gpu, output_blobs[0]);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA MemoryData forward failed  ret=%d", ret);
            return ret;
        }

#ifndef NDEBUG
        const CudaMat& output_blob = output_blobs[0];
        NCNN_LOGE("  *  forward output_blob[0] w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA MemoryData forward done");
#endif

        return 0;
    }

} // namespace ncnn
#endif // NCNN_CUDA
