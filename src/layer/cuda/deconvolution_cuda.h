// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_DECONVOLUTION_CUDA_H
#define LAYER_DECONVOLUTION_CUDA_H

#include "deconvolution.h"

namespace ncnn {

class Deconvolution_cuda : public Deconvolution
{
public:
    Deconvolution_cuda();
    ~Deconvolution_cuda() override;

    int load_param(const ParamDict& pd) override;
    int load_model(const ModelBin& mb) override;
    int upload_model(const Option& opt) override;

    using Deconvolution::forward;
    int forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& opt) const override;
    int forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& opt) const override;

private:
    int forward_cuda(
        const CudaMat& bottom_blob,
        const CudaMat& weight_blob,
        const CudaMat& bias_blob,
        int inch,
        CudaMat& top_blob) const;

    int forward_dynamic(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs) const;

private:
    CudaMat weight_blob;
    CudaMat bias_blob;
    mutable CudaMat col_blob;
    void* cublas_handle;
};

void* deconvolution_cuda_create_cublas_handle();
void deconvolution_cuda_destroy_cublas_handle(void* handle);

} // namespace ncnn

#endif // LAYER_DECONVOLUTION_CUDA_H
