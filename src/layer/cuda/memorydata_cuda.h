// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_MEMORYDATA_CUDA_H
#define NCNN_MEMORYDATA_CUDA_H

#include "memorydata.h"

#if NCNN_CUDA

namespace ncnn {

    int memorydata_cuda(const CudaMat& data_gpu, CudaMat& output_blob, CudaCompute& cmd, const Option& opt);

    class MemoryData_cuda : public MemoryData
    {
    public:
        MemoryData_cuda();

        int load_param(const ParamDict& pd) override;
        int load_model(const ModelBin& mb) override;

        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;

        CudaMat data_gpu;

    private:
        bool floating_model;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_MEMORYDATA_CUDA_H
