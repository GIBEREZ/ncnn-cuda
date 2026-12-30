// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "command.h"
#include "gpu.h"

#include <cstring>
#include <memory>

namespace test_cuda_crop {

using namespace cuda_test;

extern const char layer[] = "Crop";

static int test_cuda_crop(const ncnn::Mat& a, int offset)
{
    ncnn::ParamDict pd;
    pd.set(0, offset);
    pd.set(1, offset);
    pd.set(2, 1);
    pd.set(3, 7);
    pd.set(4, 3);
    pd.set(5, 2);
    return test_layer(layer, pd, {}, a, "offset=%d", offset);
}

static int test_cuda_crop_axis(const ncnn::Mat& a, int axis, int start, int end)
{
    ncnn::ParamDict pd;
    pd.set(9, IntArray(start));
    pd.set(10, IntArray(end));
    pd.set(11, IntArray(axis));
    return test_layer(layer, pd, {}, a, "axis=%d start=%d end=%d", axis, start, end);
}

static int test_cuda_crop_offset()
{
    return 0
           || test_cuda_crop(RandomMat(9, 7, 5), 0)
           || test_cuda_crop(RandomMat(9, 7, 5), 2);
}

static int test_cuda_crop_slice()
{
    return 0
           || test_cuda_crop_axis(RandomMat(9, 7, 5), 2, 1, 6)
           || test_cuda_crop_axis(RandomMat(9, 7, 5), 0, 0, 3)
           || test_cuda_crop_axis(RandomMat(17), 0, 1, 2)
           || test_cuda_crop_axis(RandomMat(257, 13), 1, 3, 253)
           || test_cuda_crop_axis(RandomMat(33, 17), 0, 1, 16)
           || test_cuda_crop_axis(RandomMat(256, 13, 8), 2, 32, 224)
           || test_cuda_crop_axis(RandomMat(256, 13, 8), 2, 3, 253)
           || test_cuda_crop_axis(RandomMat(129, 15, 7), -1, 1, -1)
           || test_cuda_crop_axis(RandomMat(64, 17, 7), 2, 4, 60)
           || test_cuda_crop_axis(RandomMat(63, 13, 7), 2, 0, 63)
           || test_cuda_crop_axis(RandomMat(31, 13, 5, 3), 3, 1, 30)
           || test_cuda_crop_axis(RandomMat(33, 13, 5, 3), 2, 2, 9);
}

static int test_cuda_crop_reference()
{
    const std::vector<ncnn::Mat> inputs = {RandomMat(17, 11, 7), RandomMat(9, 7, 3)};
    ncnn::ParamDict pd;
    pd.set(0, 2);
    pd.set(1, 1);
    pd.set(2, 1);
    ncnn::ParamDict expr;
    expr.set(19, std::string("1,2"));
    expr.set(20, std::string("1h,1w"));
    expr.set(21, std::string("1,2"));
    return 0
           || test_layer(layer, pd, {}, inputs, 1, "reference offsets=2,1,1")
           || test_layer(layer, expr, {}, inputs, 1, "axes=1,2 starts=1,2 ends=1h,1w");
}

// Crop control data stays INT32 even when feature storage is narrow.
static int test_cuda_crop_params(Precision precision)
{
    int index;
    if (cudaGetDevice(&index) != cudaSuccess)
        return 1;
    const ncnn::CudaDevice* device = ncnn::get_gpu_device_cuda(index);
    std::unique_ptr<ncnn::Layer> cpu(ncnn::create_layer_naive(layer));
    std::unique_ptr<ncnn::Layer> gpu(ncnn::create_layer_cuda(layer));
    if (!device || !device->is_valid() || !cpu || !gpu)
        return 1;
    gpu->cudadev = device;
    ncnn::ParamDict pd;
    pd.set(0, -233);
    if (cpu->load_param(pd) || gpu->load_param(pd) || !gpu->support_cuda)
        return 1;

    ncnn::CudaCompute cmd(device);
    ncnn::Option opt = fp32_options();
    opt.use_cuda = true;
    opt.cuda_device_index = index;
    opt.use_fp16_storage = precision == Precision::fp16;
    opt.use_bf16_storage = precision == Precision::bf16;
    opt.use_int8_storage = opt.use_int8_inference = precision == Precision::int8;
    opt.blob_cudaallocator = opt.workspace_cudaallocator = cmd.blob_allocator();

    const int roi[] = {2, 1, 1, 2, 7, 5, 3, 2};
    ncnn::Mat params(8);
    if (params.empty() || !opt.blob_cudaallocator)
        return 1;
    std::memcpy(params.data, roi, sizeof(roi));
    const std::vector<ncnn::Mat> inputs = {encode(RandomMat(11, 7, 5, 7), precision), params};
    std::vector<ncnn::Mat> expected(1);
    if (inputs[0].empty() || cpu->forward(inputs, expected, fp32_options()) || expected[0].empty())
        return 1;

    std::vector<ncnn::CudaMat> uploaded(2), output(1);
    cmd.record_clone(inputs[0], uploaded[0], opt);
    cmd.record_clone(params, uploaded[1], opt);
    if (cmd.submit_and_wait() || uploaded[0].empty() || uploaded[1].elemsize != sizeof(int))
        return 1;
    if (gpu->forward(uploaded, output, cmd, opt) || output[0].empty())
        return 1;
    ncnn::Mat actual;
    cmd.record_clone(output[0], actual, opt);
    const ncnn::Mat& ref = expected[0];
    if (cmd.submit_and_wait() || actual.empty() || actual.dims != ref.dims || actual.elemsize != ref.elemsize
        || actual.w != ref.w || actual.h != ref.h || actual.d != ref.d || actual.c != ref.c)
        return 1;
    const size_t bytes = (size_t)ref.w * ref.h * ref.d * ref.elemsize;
    for (int q = 0; q < ref.c; q++)
        if (std::memcmp(actual.channel(q).data, ref.channel(q).data, bytes))
            return 1;
    return 0;
}

int run()
{
    return 0
           || test_cuda_crop_offset()
           || test_cuda_crop_slice()
           || test_cuda_crop_reference()
           || test_check("int32-roi", test_cuda_crop_params);
}

} // namespace test_cuda_crop
#endif // NCNN_CUDA
