// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CONV_CUDA_H
#define NCNN_CONV_CUDA_H
// CUDA
#include "layer.h"

namespace ncnn {

void* convolution_cuda_create_cublas_handle();
void convolution_cuda_destroy_cublas_handle(void* handle);

class Convolution_cuda : public Layer
{
public:
    Convolution_cuda();
    ~Convolution_cuda() override;
    int load_param(const ParamDict& pd) override;
    int load_model(const ModelBin& mb) override;
    int upload_model(const Option& opt) override;
    using Layer::forward;
    int forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const override;
    int Convolution_cuda_forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const;

public:
    Layer* padding;
    CudaMat weight_blob;
    CudaMat bias_blob;

    int num_output;
    int kernel_w;
    int kernel_h;
    int pad_left;
    int pad_right;
    int pad_top;
    int pad_bottom;
    float pad_value;
    int dilation_w;
    int dilation_h;
    int stride_w;
    int stride_h;
    int dynamic_weight;
    int weight_data_size;
    int bias_term;
    int activation_type;
    Mat activation_params;

    mutable CudaMat workspace_blob;
    mutable CudaMat winograd_weight_blob;
    mutable CudaMat winograd_output_blob;
    mutable void* cublas_handle;
};

} // namespace ncnn

#endif //NCNN_CONV_CUDA_H
