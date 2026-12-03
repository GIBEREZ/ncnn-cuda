// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

static void set_memorydata_params(ncnn::ParamDict& pd, const ncnn::Mat& a)
{
    pd.set(0, a.w);
    if (a.dims >= 2)
        pd.set(1, a.h);
    if (a.dims == 4)
        pd.set(11, a.d);
    if (a.dims >= 3)
        pd.set(2, a.c);
}

static int test_memorydata(const ncnn::Mat& a)
{
    ncnn::ParamDict pd;
    set_memorydata_params(pd, a);
    pd.set(21, a.elemsize == 1u ? 3 : 1);

    std::vector<ncnn::Mat> weights(1);
    weights[0] = a;

    std::vector<ncnn::Mat> as(0);

    int ret = test_layer("MemoryData", pd, weights, as, 1);
    if (ret != 0)
    {
        fprintf(stderr, "test_memorydata failed a.dims=%d a=(%d %d %d %d)\n", a.dims, a.w, a.h, a.d, a.c);
    }

    return ret;
}

static int test_memorydata_4d()
{
    return 0
           || test_memorydata(RandomMat(5, 7, 3, 16))
           || test_memorydata(RandomMat(3, 5, 4, 13))
           || test_memorydata(RandomS8Mat(5, 7, 3, 16))
           || test_memorydata(RandomS8Mat(3, 5, 4, 13));
}

static int test_memorydata_0()
{
    return 0
           || test_memorydata(RandomMat(5, 7, 16))
           || test_memorydata(RandomMat(3, 5, 13))
           || test_memorydata(RandomS8Mat(5, 7, 16))
           || test_memorydata(RandomS8Mat(3, 5, 13));
}

static int test_memorydata_1()
{
    return 0
           || test_memorydata(RandomMat(6, 16))
           || test_memorydata(RandomMat(7, 15))
           || test_memorydata(RandomS8Mat(6, 16))
           || test_memorydata(RandomS8Mat(7, 15));
}

static int test_memorydata_2()
{
    return 0
           || test_memorydata(RandomMat(128))
           || test_memorydata(RandomMat(127))
           || test_memorydata(RandomS8Mat(128))
           || test_memorydata(RandomS8Mat(127));
}

static int test_memorydata_boundary()
{
    return 0
           || test_memorydata(RandomMat(1))
           || test_memorydata(RandomMat(1, 1))
           || test_memorydata(RandomMat(1, 1, 1))
           || test_memorydata(RandomMat(1, 1, 1, 1));
}

#if NCNN_CUDA
static int download_memorydata_cuda(ncnn::Mat& dst, const ncnn::CudaMat& src)
{
    dst.create_like(src);
    if (dst.empty())
    {
        return -100;
    }

    ncnn::cudaError_t err = ncnn::cudaMemcpy(dst.data, src.gpu_data, (size_t)src.total() * src.elemsize, ncnn::cudaMemcpyDeviceToHost);
    return err == ncnn::cudaSuccess ? 0 : -1;
}

class MemoryDataModelBin : public ncnn::ModelBin
{
public:
    MemoryDataModelBin()
        : requested_w(0), requested_type(-1), calls(0)
    {
    }

    ncnn::Mat load(int w, int type) const override
    {
        requested_w = w;
        requested_type = type;
        calls++;

        ncnn::Mat m(w);
        m.fill(0.25f);
        return m;
    }

    mutable int requested_w;
    mutable int requested_type;
    mutable int calls;
};

static int test_memorydata_cuda_param_dispatch(int w, int h, int d, int c, int load_type, int expected_w)
{
    ncnn::ParamDict pd;
    pd.set(0, w);
    if (h != 0)
        pd.set(1, h);
    if (d != 0)
        pd.set(11, d);
    if (c != 0)
        pd.set(2, c);
    if (load_type >= 0)
        pd.set(21, load_type);

    const int expected_type = load_type >= 0 ? load_type : 1;
    ncnn::Layer* cpu_op = ncnn::create_layer_cpu(ncnn::layer_to_index("MemoryData"));
    ncnn::Layer* cuda_op = ncnn::create_layer_cuda(ncnn::layer_to_index("MemoryData"));
    if (!cpu_op || !cuda_op)
    {
        delete cpu_op;
        delete cuda_op;
        return -1;
    }

    MemoryDataModelBin cpu_bin;
    MemoryDataModelBin cuda_bin;
    int ret = 0;
    if (cpu_op->load_param(pd) != 0 || cuda_op->load_param(pd) != 0
            || cpu_op->load_model(cpu_bin) != 0 || cuda_op->load_model(cuda_bin) != 0)
    {
        ret = -1;
    }
    else if (expected_w != 0
             && (cpu_bin.calls != 1 || cuda_bin.calls != 1
                 || cpu_bin.requested_w != expected_w || cuda_bin.requested_w != expected_w
                 || cpu_bin.requested_type != expected_type || cuda_bin.requested_type != expected_type))
    {
        ret = -1;
    }
    else if (expected_w == 0 && (cpu_bin.calls != 0 || cuda_bin.calls != 0))
    {
        ret = -1;
    }

    ncnn::Option opt;
    opt.use_cuda = true;
    const std::vector<ncnn::Mat> cpu_bottom_blobs;
    const std::vector<ncnn::CudaMat> cuda_bottom_blobs;
    std::vector<ncnn::Mat> cpu_top_blobs(1);
    std::vector<ncnn::CudaMat> cuda_top_blobs(1);
    if (ret == 0 && (cpu_op->forward(cpu_bottom_blobs, cpu_top_blobs, opt) != 0
                     || cuda_op->forward(cuda_bottom_blobs, cuda_top_blobs, opt) != 0))
    {
        ret = -1;
    }

    ncnn::Mat cuda_top_blob;
    if (ret == 0 && download_memorydata_cuda(cuda_top_blob, cuda_top_blobs[0]) != 0)
    {
        ret = -1;
    }
    if (ret == 0 && expected_w != 0 && CompareMat(cpu_top_blobs[0], cuda_top_blob) != 0)
    {
        ret = -1;
    }
    if (ret == 0 && expected_w == 0
            && (cpu_top_blobs[0].dims != 1 || cpu_top_blobs[0].w != 1
                || cuda_top_blob.dims != 1 || cuda_top_blob.w != 1))
    {
        ret = -1;
    }

    if (ret != 0)
    {
        fprintf(stderr, "test_memorydata CUDA param dispatch failed w=%d h=%d d=%d c=%d load_type=%d\n", w, h, d, c, load_type);
    }

    delete cpu_op;
    delete cuda_op;
    return ret;
}

static int test_memorydata_cuda_contract()
{
    const ncnn::Mat data = RandomMat(2048, 5);

    ncnn::ParamDict pd;
    set_memorydata_params(pd, data);
    pd.set(21, 1);

    std::vector<ncnn::Mat> weights(1);
    weights[0] = data;

    ncnn::Layer* op = ncnn::create_layer_cuda(ncnn::layer_to_index("MemoryData"));
    if (!op || !op->support_cuda)
    {
        delete op;
        fprintf(stderr, "test_memorydata CUDA layer unavailable\n");
        return -1;
    }

    ncnn::ModelBinFromMatArray mb(weights.data());
    if (op->load_param(pd) != 0 || op->load_model(mb) != 0 || op->upload_model(ncnn::Option()) != 0)
    {
        delete op;
        fprintf(stderr, "test_memorydata CUDA model upload failed\n");
        return -1;
    }

    ncnn::Option opt;
    opt.use_cuda = true;
    const std::vector<ncnn::CudaMat> bottom_blobs;

    std::vector<ncnn::CudaMat> top_blobs_a(1);
    std::vector<ncnn::CudaMat> top_blobs_b(1);
    if (op->forward(bottom_blobs, top_blobs_a, opt) != 0 || op->forward(bottom_blobs, top_blobs_b, opt) != 0)
    {
        delete op;
        fprintf(stderr, "test_memorydata CUDA zero-input forward failed\n");
        return -1;
    }
    if (top_blobs_a[0].empty() || top_blobs_b[0].empty() || top_blobs_a[0].gpu_data == top_blobs_b[0].gpu_data)
    {
        delete op;
        fprintf(stderr, "test_memorydata CUDA outputs are empty or alias\n");
        return -1;
    }

    ncnn::Mat host_a;
    ncnn::Mat host_b;
    if (download_memorydata_cuda(host_a, top_blobs_a[0]) != 0 || download_memorydata_cuda(host_b, top_blobs_b[0]) != 0
            || CompareMat(host_a, data) != 0 || CompareMat(host_b, data) != 0)
    {
        delete op;
        fprintf(stderr, "test_memorydata CUDA initial outputs do not match model data\n");
        return -1;
    }

    if (ncnn::cudaMemset(top_blobs_a[0].gpu_data, 0, (size_t)top_blobs_a[0].total() * top_blobs_a[0].elemsize) != ncnn::cudaSuccess
            || download_memorydata_cuda(host_b, top_blobs_b[0]) != 0
            || CompareMat(host_b, data) != 0)
    {
        delete op;
        fprintf(stderr, "test_memorydata CUDA output independence failed\n");
        return -1;
    }

    const void* reused_output = top_blobs_b[0].gpu_data;
    if (op->forward(bottom_blobs, top_blobs_b, opt) != 0
            || top_blobs_b[0].gpu_data != reused_output
            || download_memorydata_cuda(host_b, top_blobs_b[0]) != 0
            || CompareMat(host_b, data) != 0)
    {
        delete op;
        fprintf(stderr, "test_memorydata CUDA repeated forward failed\n");
        return -1;
    }

    std::vector<ncnn::CudaMat> top_blobs_c(1);
    if (op->forward(bottom_blobs, top_blobs_c, opt) != 0
            || top_blobs_c[0].empty()
            || top_blobs_c[0].gpu_data == top_blobs_b[0].gpu_data
            || download_memorydata_cuda(host_a, top_blobs_c[0]) != 0
            || CompareMat(host_a, data) != 0)
    {
        delete op;
        fprintf(stderr, "test_memorydata CUDA fresh output failed\n");
        return -1;
    }

    delete op;
    return 0;
}
#endif // NCNN_CUDA

int main()
{
    SRAND(7767517);

    int ret = 0
           || test_memorydata_boundary()
           || test_memorydata_4d()
           || test_memorydata_0()
           || test_memorydata_1()
           || test_memorydata_2();

#if NCNN_CUDA
    if (ret == 0)
        ret = test_memorydata_cuda_contract();
    if (ret == 0)
        ret = test_memorydata_cuda_param_dispatch(128, 0, 0, 0, -1, 128)
              || test_memorydata_cuda_param_dispatch(7, 15, 0, 0, 0, 105)
              || test_memorydata_cuda_param_dispatch(3, 5, 0, 13, 1, 195)
              || test_memorydata_cuda_param_dispatch(3, 5, 4, 13, 1, 780)
              || test_memorydata_cuda_param_dispatch(0, 0, 0, 0, 1, 0);
#endif

    return ret;
}
