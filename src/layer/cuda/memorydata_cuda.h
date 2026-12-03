// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_MEMORYDATA_CUDA_H
#define NCNN_MEMORYDATA_CUDA_H

#include "memorydata.h"

namespace ncnn {

int memorydata_cuda_upload(const Mat& data, CudaMat& data_gpu);
int memorydata_cuda_forward(const CudaMat& data_gpu, CudaMat& output_blob);

class MemoryData_cuda : public MemoryData
{
public:
    MemoryData_cuda();

    int load_param(const ParamDict& pd) override;
    int load_model(const ModelBin& mb) override;
    int upload_model(const Option& opt) override;

    using MemoryData::forward;
    int forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& opt) const override;

public:
    CudaMat data_gpu;
};

} // namespace ncnn

#endif // NCNN_MEMORYDATA_CUDA_H
