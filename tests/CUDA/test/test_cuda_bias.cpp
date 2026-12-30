// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "command.h"
#include "gpu.h"
#include <cstring>
#include <memory>

namespace test_cuda_bias {

using namespace cuda_test;

extern const char layer[] = "Bias";

static int test_cuda_bias(const ncnn::Mat& a)
{
    ncnn::ParamDict pd;
    pd.set(0, a.c);
    return test_layer(layer, pd, {RandomMat(a.c)}, a, "channels=%d", a.c);
}

static int test_cuda_bias_channels()
{
    return 0
           || test_cuda_bias(RandomMat(7, 5, 1))
           || test_cuda_bias(RandomMat(9, 3, 5))
           || test_cuda_bias(RandomMat(5, 3, 2, 4))
           || test_cuda_bias(RandomMat(1))
           || test_cuda_bias(RandomMat(1, 1, 257))
           || test_cuda_bias(RandomMat(256, 17))
           || test_cuda_bias(RandomMat(56, 56, 64));
}

// Pass the original FP32 bias directly to load_model. Rounding it to either
// 16-bit format would lose the residual after cancellation.
static int check_bias_precision(Precision precision)
{
    int index;
    if (cudaGetDevice(&index) != cudaSuccess)
        return 1;
    const ncnn::CudaDevice* device = ncnn::get_gpu_device_cuda(index);
    std::unique_ptr<ncnn::Layer> gpu(ncnn::create_layer_cuda(layer));
    if (!device || !gpu || !gpu->support_cuda)
        return 1;
    gpu->cudadev = device;

    ncnn::ParamDict pd;
    pd.set(0, 1);
    ncnn::Mat bias(1);
    bias[0] = 1.f + 1.f / 4096;
    const ncnn::Mat weights[] = {bias};
    if (gpu->load_param(pd) || gpu->load_model(ncnn::ModelBinFromMatArray(weights)))
        return 1;

    ncnn::Option opt = fp32_options();
    opt.use_cuda = true;
    opt.cuda_device_index = index;
    opt.use_fp16_storage = precision == Precision::fp16;
    opt.use_bf16_storage = precision == Precision::bf16;
    ncnn::CudaTransfer transfer(device);
    if (gpu->upload_model(transfer, opt) || transfer.submit_and_wait())
        return 1;

    ncnn::CudaCompute cmd(device);
    opt.blob_cudaallocator = opt.workspace_cudaallocator = cmd.blob_allocator();
    ncnn::CudaMat input;
    ncnn::Mat value(1);
    value[0] = -1.f;
    cmd.record_clone(encode(value, precision), input, opt);
    if (input.empty() || gpu->forward_inplace(input, cmd, opt))
        return 1;
    ncnn::Mat actual, expected(1);
    expected[0] = 1.f / 4096;
    const ncnn::Mat encoded = encode(expected, precision);
    cmd.record_clone(input, actual, opt);
    return cmd.submit_and_wait() || actual.empty() || actual.elemsize != encoded.elemsize
           || std::memcmp(actual.data, encoded.data, encoded.elemsize) != 0;
}

int run()
{
    if (test_cuda_bias_channels())
        return 1;
    if (current_precision() == Precision::fp16 || current_precision() == Precision::bf16)
        return test_check("FP32 bias cancellation", check_bias_precision);
    return 0;
}

} // namespace test_cuda_bias
#endif // NCNN_CUDA
