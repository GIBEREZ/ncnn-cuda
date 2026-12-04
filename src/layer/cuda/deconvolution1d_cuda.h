// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_DECONVOLUTION1D_CUDA_H
#define LAYER_DECONVOLUTION1D_CUDA_H

#include "deconvolution1d.h"

#if NCNN_CUDA

namespace ncnn {

void* deconvolution1d_cuda_create_cublas_handle();
void deconvolution1d_cuda_destroy_cublas_handle(void* handle);
int deconvolution1d_cuda_forward(
    const CudaMat& bottom_blob,
    const CudaMat& weight_data,
    const CudaMat& bias_data,
    int inch,
    int num_output,
    int kernel_w,
    int dilation_w,
    int stride_w,
    int pad_left,
    int pad_right,
    int output_pad_right,
    int output_w,
    int activation_type,
    float activation_param0,
    float activation_param1,
    bool dynamic_weight,
    void* cublas_handle,
    CudaMat& col_blob,
    CudaMat& top_blob);

class Deconvolution1D_cuda : public Deconvolution1D
{
public:
    Deconvolution1D_cuda();
    ~Deconvolution1D_cuda() override;

    int load_param(const ParamDict& pd) override;
    int load_model(const ModelBin& mb) override;

    using Deconvolution1D::forward;
    int forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& opt) const override;
    int forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& opt) const override;

private:
    CudaMat weight_blob;
    CudaMat bias_blob;
    mutable CudaMat col_blob;
    void* cublas_handle;
};

} // namespace ncnn

#endif // NCNN_CUDA

#endif // LAYER_DECONVOLUTION1D_CUDA_H
