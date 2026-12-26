// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CUDA_TEST_GEMM_FIXTURE_H
#define NCNN_CUDA_TEST_GEMM_FIXTURE_H

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "command.h"
#include "gpu.h"
#include "layer_type.h"

#include <memory>

namespace test_cuda_gemm {

// Dispatch checks deliberately reuse a prepared layer across shapes. The
// quantized model checks also need a byte reader and exact, custom oracles.
class GemmFixture
{
public:
    ncnn::Option opt = cuda_test::fp32_options();
    std::unique_ptr<ncnn::CudaCompute> cmd;
    std::unique_ptr<ncnn::Layer> op;

    ~GemmFixture()
    {
        if (created) op->destroy_pipeline(opt);
    }

    int init(const ncnn::Option& options)
    {
        opt = options;
        opt.use_cuda = true;
        if (cudaGetDevice(&opt.cuda_device_index) != cudaSuccess) return -1;
        device = ncnn::get_gpu_device_cuda(opt.cuda_device_index);
        if (!device || !device->is_valid()) return -1;

        cmd.reset(new ncnn::CudaCompute(device));
        cudaStream_t stream = nullptr;
        if (cmd->get_stream(stream) || !stream || stream == cudaStreamLegacy || stream == cudaStreamPerThread)
            return -1;
        opt.blob_cudaallocator = opt.workspace_cudaallocator = cmd->blob_allocator();
        if (!opt.blob_cudaallocator) return -1;

        op.reset(ncnn::create_layer_cuda(ncnn::LayerType::Gemm));
        if (!op) return -1;
        op->cudadev = device;
        return 0;
    }

    int prepare()
    {
        if (!op->support_cuda || op->create_pipeline(opt)) return -1;
        created = true;
        ncnn::Option upload = opt;
        upload.blob_cudaallocator = upload.workspace_cudaallocator = nullptr;
        ncnn::CudaTransfer transfer(device);
        return op->upload_model(transfer, upload) || transfer.submit_and_wait();
    }

    int forward(const std::vector<ncnn::Mat>& inputs, ncnn::Mat& result)
    {
        std::vector<ncnn::CudaMat> gpu(inputs.size()), output(1);
        for (size_t i = 0; i < inputs.size(); ++i)
        {
            cmd->record_clone(inputs[i], gpu[i], opt);
            if (gpu[i].empty() || gpu[i].elemsize != inputs[i].elemsize) return -1;
        }
        if (op->one_blob_only && gpu.size() != 1) return -1;
        const int ret = op->one_blob_only ? op->forward(gpu[0], output[0], *cmd, opt)
                                          : op->forward(gpu, output, *cmd, opt);
        if (ret || output.size() != 1 || output[0].empty()) return -1;
        cmd->record_clone(output[0], result, opt);
        return cmd->submit_and_wait() || result.empty();
    }

    int finish()
    {
        if (!created) return -1;
        created = false;
        return op->destroy_pipeline(opt);
    }

private:
    const ncnn::CudaDevice* device = nullptr;
    bool created = false;
};

int check_dispatch(cuda_test::Precision precision);
#if NCNN_WEIGHT_QUANT
int check_weight_quant(cuda_test::Precision precision);
#endif

inline int check_special_paths()
{
    if (cuda_test::test_check("Gemm dispatch", check_dispatch)) return 1;
#if NCNN_WEIGHT_QUANT
    if (cuda_test::test_check("Gemm weight quantization", check_weight_quant)) return 1;
#endif
    return 0;
}

} // namespace test_cuda_gemm
#endif // NCNN_CUDA
#endif // NCNN_CUDA_TEST_GEMM_FIXTURE_H
