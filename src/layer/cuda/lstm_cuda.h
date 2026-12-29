// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_LSTM_CUDA_H
#define NCNN_LSTM_CUDA_H

#include "layer.h"

#if NCNN_CUDA
namespace ncnn {

    struct LSTMCudaModel
    {
        CudaMat input_weights;
        CudaMat recurrent_weights;
        CudaMat bias;
        CudaMat projection;
#if NCNN_INT8
        CudaMat input_descales;
        CudaMat recurrent_descales;
#endif
        bool bf16 = false;
    };

    int lstm_cuda(const CudaMat* input_blobs, CudaMat* output_blobs, bool initial_state, bool final_state,
                 const LSTMCudaModel& model, int direction, int hidden_size, CudaCompute& cmd, const Option& opt);

    class LSTM_cuda : public Layer
    {
    public:
        LSTM_cuda();
        int load_param(const ParamDict& pd) override;
        int load_model(const ModelBin& mb) override;

        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;

    private:
        int run(const CudaMat* input_blobs, CudaMat* output_blobs, bool initial_state, bool final_state, CudaCompute& cmd, const Option& opt) const;

        int num_input = 0;
        int num_output = 0;
        int hidden_size = 0;
        int direction = 0;
        int int8_scale_term = 0;
        Mat input_weights;
        Mat recurrent_weights;
        Mat bias;
        Mat projection;
#if NCNN_INT8
        Mat input_descales;
        Mat recurrent_descales;
#endif
        LSTMCudaModel model;
    };

} // namespace ncnn
#endif // NCNN_CUDA

#endif // NCNN_LSTM_CUDA_H
