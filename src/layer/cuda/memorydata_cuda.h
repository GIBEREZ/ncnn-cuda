// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_MEMORYDATA_CUDA_H
#define NCNN_MEMORYDATA_CUDA_H

#include "memorydata.h"

#if NCNN_CUDA
namespace ncnn {

    int memorydata_cuda_upload(const Mat& data, CudaMat& data_gpu);
    int memorydata_cuda(const CudaMat& data_gpu, CudaMat& output_blob);

    class MemoryData_cuda : public MemoryData
    {
    public:
        MemoryData_cuda();

        int load_param(const ParamDict& pd) override;
        int load_model(const ModelBin& mb) override;
        int create_pipeline(const Option& opt) override;
        int upload_model(const Option& opt) override;

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const override;

        CudaMat data_gpu;

    private:
        enum Storage
        {
            Native,
            Float16,
            BFloat16
        };
        Storage uploaded_storage;
        bool floating_model;
    };

} // namespace ncnn
#endif // NCNN_CUDA

#endif // NCNN_MEMORYDATA_CUDA_H
