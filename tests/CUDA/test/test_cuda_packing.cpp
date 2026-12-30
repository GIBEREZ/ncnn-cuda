// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "command.h"
#include "gpu.h"

#include <memory>

namespace test_cuda_packing {

using namespace cuda_test;

extern const char layer[] = "Packing";

static int test_cuda_packing(const ncnn::Mat& a, int outpack)
{
    ncnn::ParamDict pd;
    pd.set(0, outpack);
    pd.set(1, 0);
    if (current_precision() == Precision::int8 && a.elempack != 1)
    {
        // Packed INT8 and floating point tensors can share a byte width.
        pd.set(2, 4);
        pd.set(3, 4);
    }
    return test_layer(layer, pd, {}, a, "pack=%d to %d", a.elempack, outpack);
}

static int check_raw_int8(Precision);

static int test_cuda_packing_lanes()
{
    const ncnn::Mat a = RandomMat(7, 5, 8);
    ncnn::Mat packed;
    ncnn::convert_packing(a, packed, 4, fp32_options());
    if (packed.empty() || packed.elempack != 4) return 1;

    return 0
           || test_cuda_packing(a, 4)
           || (current_precision() == Precision::int8 && test_check("INT8 packing with padding and all byte values", check_raw_int8))
           || test_cuda_packing(packed, 1)
           || test_cuda_packing(packed, 8);
}

// The quantizer clips at -127. Exercise all 256 byte patterns directly and
// compare only the lanes that CPU Packing defines when padding is enabled.
static int check_int8_lanes(int inpack, int outpack, int channels, int w = 17, int h = 4)
{
    int index;
    if (cudaGetDevice(&index) != cudaSuccess) return 1;
    const ncnn::CudaDevice* device = ncnn::get_gpu_device_cuda(index);
    std::unique_ptr<ncnn::Layer> cpu(ncnn::create_layer_naive(layer));
    std::unique_ptr<ncnn::Layer> gpu(ncnn::create_layer_cuda(layer));
    if (!device || !device->is_valid() || !cpu || !gpu) return 1;

    ncnn::ParamDict pd;
    pd.set(0, outpack);
    pd.set(1, (channels * inpack) % outpack != 0 ? 1 : 0);
    pd.set(2, 4);
    pd.set(3, 4);
    gpu->cudadev = device;
    if (cpu->load_param(pd) || gpu->load_param(pd) || !gpu->support_cuda || !gpu->support_int8_storage) return 1;

    ncnn::Mat input(w, h, channels, (size_t)inpack, inpack);
    if (input.empty()) return 1;
    const int spatial = input.w * input.h;
    for (int q = 0; q < input.c; ++q)
    {
        unsigned char* p = input.channel(q);
        for (int i = 0; i < spatial * inpack; ++i)
            p[i] = (unsigned char)(q * spatial * inpack + i);
    }

    ncnn::Mat expected, actual;
    if (cpu->forward(input, expected, fp32_options()) || expected.empty() || expected.elempack != outpack) return 1;
    ncnn::CudaCompute cmd(device);
    ncnn::Option opt = fp32_options();
    opt.use_cuda = opt.use_int8_inference = opt.use_int8_storage = true;
    opt.cuda_device_index = index;
    opt.blob_cudaallocator = opt.workspace_cudaallocator = cmd.blob_allocator();
    ncnn::CudaMat bottom, top;
    ncnn::Mat raw = input;
    raw.elempack = 1;
    cmd.record_clone(raw, bottom, opt);
    if (bottom.empty() || gpu->forward(bottom, top, cmd, opt) || top.empty()) return 1;
    cmd.record_clone(top, actual, opt);
    if (cmd.submit_and_wait() || actual.empty() || actual.dims != expected.dims || actual.w != expected.w
        || actual.h != expected.h || actual.c != expected.c || actual.elemsize != expected.elemsize) return 1;
    for (int q = 0; q < channels * inpack; ++q)
    {
        const unsigned char* ref = expected.channel(q / outpack);
        const unsigned char* out = actual.channel(q / outpack);
        for (int i = 0; i < spatial; ++i)
            if (ref[i * outpack + q % outpack] != out[i * outpack + q % outpack]) return 1;
    }
    return 0;
}

static int check_raw_int8(Precision)
{
    return 0
           || check_int8_lanes(1, 4, 5)
           || check_int8_lanes(1, 8, 15)
           || check_int8_lanes(4, 8, 2, 7, 5)
           || check_int8_lanes(1, 8, 16, 13, 5)
           || check_int8_lanes(1, 8, 16)
           || check_int8_lanes(4, 8, 4)
           || check_int8_lanes(8, 4, 2)
           || check_int8_lanes(8, 1, 2)
           || check_int8_lanes(16, 1, 1);
}

int run()
{
    int ret = test_cuda_packing_lanes();
    if (current_precision() == Precision::int8)
    {
        const ncnn::Mat input = make_input(ncnn::Mat(13, 5, 16), 127.f);
        ncnn::Mat packed;
        ncnn::convert_packing(input, packed, 8, fp32_options());
        if (packed.empty() || packed.elempack != 8) return 1;
        ret |= test_cuda_packing(input, 8);
        ret |= test_cuda_packing(packed, 1);
        ret |= test_cuda_packing(packed, 4);
        ret |= test_cuda_packing(packed, 8);
    }

    ret |= test_cuda_packing(RandomMat(32), 4);
    ret |= test_cuda_packing(RandomMat(7, 12), 4);
    ret |= test_cuda_packing(RandomMat(5, 3, 2, 8), 4);
    ret |= test_cuda_packing(RandomMat(5, 3, 7), 4);
    return ret;
}

} // namespace test_cuda_packing
#endif // NCNN_CUDA
