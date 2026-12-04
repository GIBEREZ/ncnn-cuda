// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#if NCNN_CUDA

#include <atomic>
#include <cmath>
#include <memory>
#include <thread>

static ncnn::Mat copy_cuda_to_cpu(const ncnn::CudaMat& cuda_mat)
{
    ncnn::Mat mat;
    if (cuda_mat.dims == 1)
        mat.create(cuda_mat.w, cuda_mat.elemsize);
    else if (cuda_mat.dims == 2)
        mat.create(cuda_mat.w, cuda_mat.h, cuda_mat.elemsize);
    else if (cuda_mat.dims == 3)
        mat.create(cuda_mat.w, cuda_mat.h, cuda_mat.c, cuda_mat.elemsize);
    else if (cuda_mat.dims == 4)
        mat.create(cuda_mat.w, cuda_mat.h, cuda_mat.d, cuda_mat.c, cuda_mat.elemsize);

    if (!mat.empty())
    {
        const ncnn::cudaError_t error = ncnn::cudaMemcpy(mat.data, cuda_mat.gpu_data, mat.total() * mat.elemsize,
                                                        ncnn::cudaMemcpyDeviceToHost);
        if (error != ncnn::cudaSuccess)
        {
            fprintf(stderr, "LRN CUDA download failed: %s\n", ncnn::cudaGetErrorString(error));
            mat.release();
        }
    }
    return mat;
}

static float max_abs_difference(const ncnn::Mat& expected, const ncnn::Mat& output)
{
    float max_error = 0.f;
    for (int q = 0; q < expected.c; q++)
    {
        const float* reference = expected.channel(q);
        const float* result = output.channel(q);
        for (int i = 0; i < expected.w * expected.h * expected.d; i++)
        {
            const float error = std::fabs(reference[i] - result[i]);
            if (error > max_error)
                max_error = error;
        }
    }
    return max_error;
}

static ncnn::ParamDict lrn_params(int region_type, int local_size, float alpha, float beta, float bias)
{
    ncnn::ParamDict pd;
    pd.set(0, region_type);
    pd.set(1, local_size);
    pd.set(2, alpha);
    pd.set(3, beta);
    pd.set(4, bias);
    return pd;
}

static ncnn::Option lrn_option()
{
    ncnn::Option opt;
    opt.lightmode = false;
    opt.num_threads = 1;
    opt.use_packing_layout = false;
    opt.use_cuda = true;
    return opt;
}

struct LrnCudaRun
{
    LrnCudaRun(const char* name, const ncnn::Mat& input)
        : name(name), input(input), expected(input.clone()), input_cuda(input), inplace_cuda(input)
    {
    }

    int run(ncnn::Layer& layer, const ncnn::Option& opt)
    {
        const int forward_ret = layer.forward(input_cuda, output_cuda, opt);
        const int inplace_ret = layer.forward_inplace(inplace_cuda, opt);
        if (forward_ret != 0 || inplace_ret != 0 || output_cuda.empty())
        {
            fprintf(stderr, "LRN %s launch failed, forward=%d inplace=%d\n", name, forward_ret, inplace_ret);
            return -1;
        }
        return 0;
    }

    int check() const
    {
        const ncnn::Mat output = copy_cuda_to_cpu(output_cuda);
        const ncnn::Mat inplace_output = copy_cuda_to_cpu(inplace_cuda);
        const ncnn::Mat forward_input = copy_cuda_to_cpu(input_cuda);
        if (output.empty() || inplace_output.empty() || forward_input.empty()
            || CompareMat(expected, output, 0.001f) != 0
            || CompareMat(expected, inplace_output, 0.001f) != 0
            || CompareMat(output, inplace_output, 0.000001f) != 0
            || CompareMat(input, forward_input, 0.f) != 0)
        {
            fprintf(stderr, "LRN %s mismatch for shape=(%d,%d,%d,%d)\n", name, input.w, input.h, input.d, input.c);
            return -1;
        }

        fprintf(stdout, "LRN %s shape=(%d,%d,%d,%d) max_abs_error forward=%.9g inplace=%.9g\n",
                name, input.w, input.h, input.d, input.c,
                max_abs_difference(expected, output), max_abs_difference(expected, inplace_output));
        return 0;
    }

    const char* name;
    ncnn::Mat input;
    ncnn::Mat expected;
    ncnn::CudaMat input_cuda;
    ncnn::CudaMat output_cuda;
    ncnn::CudaMat inplace_cuda;
};

static int test_lrn_cuda_case(const char* name, const ncnn::Mat& input,
                              int region_type, int local_size,
                              float alpha, float beta, float bias)
{
    const ncnn::ParamDict pd = lrn_params(region_type, local_size, alpha, beta, bias);
    const ncnn::Option opt = lrn_option();
    std::unique_ptr<ncnn::Layer> cpu(ncnn::create_layer_cpu("LRN"));
    std::unique_ptr<ncnn::Layer> cuda(ncnn::create_layer_cuda("LRN"));
    if (!cpu || !cuda || !cuda->support_cuda || !cuda->support_inplace
        || cpu->load_param(pd) != 0 || cuda->load_param(pd) != 0)
    {
        fprintf(stderr, "LRN %s layer initialization failed\n", name);
        return -1;
    }

    LrnCudaRun run(name, input);
    if (run.input_cuda.empty() || run.inplace_cuda.empty() || cpu->forward_inplace(run.expected, opt) != 0)
    {
        fprintf(stderr, "LRN %s input or CPU reference setup failed\n", name);
        return -1;
    }
    if (run.run(*cuda, opt) != 0)
        return -1;
    return run.check();
}

static int test_lrn_perf_shapes()
{
    const int across[][3] = {{224, 224, 3}, {112, 112, 32}, {56, 56, 64}, {28, 28, 128}, {14, 14, 256}};
    const int within[][3] = {{56, 56, 64}, {28, 28, 128}};
    for (const auto& shape : across)
    {
        if (test_lrn_cuda_case("perf-shape-across", RandomMat(shape[0], shape[1], shape[2]),
                               0, 5, 0.0001f, 0.75f, 2.f) != 0)
            return -1;
    }
    for (const auto& shape : within)
    {
        if (test_lrn_cuda_case("perf-shape-within", RandomMat(shape[0], shape[1], shape[2]),
                               1, 3, 0.0001f, 0.75f, 2.f) != 0)
            return -1;
    }
    return 0;
}

static int test_lrn_concurrent(int device)
{
    const ncnn::ParamDict pd = lrn_params(1, 17, 0.8f, 0.65f, 0.4f);
    const ncnn::Option opt = lrn_option();
    std::unique_ptr<ncnn::Layer> cuda(ncnn::create_layer_cuda("LRN"));
    if (!cuda || !cuda->support_cuda || cuda->load_param(pd) != 0)
        return -1;

    // RandomMat uses a shared RNG. Make different inputs before starting the threads.
    const ncnn::Mat inputs[] = {RandomMat(39, 19, 9), RandomMat(19, 11, 17),
                                RandomMat(45, 31, 7), RandomMat(23, 37, 5)};
    const char* names[] = {"concurrent-0-first", "concurrent-0-second", "concurrent-1-first", "concurrent-1-second"};
    std::atomic<int> ready(0);
    int results[2] = {-1, -1};
    auto worker = [&](int index) {
        const ncnn::cudaError_t device_ret = ncnn::cudaSetDevice(device);
        LrnCudaRun first(names[index * 2], inputs[index * 2]);
        LrnCudaRun second(names[index * 2 + 1], inputs[index * 2 + 1]);
        first.output_cuda.create_like(first.input_cuda);
        second.output_cuda.create_like(second.input_cuda);
        std::unique_ptr<ncnn::Layer> cpu(ncnn::create_layer_cpu("LRN"));
        const bool prepared = device_ret == ncnn::cudaSuccess && cpu && cpu->load_param(pd) == 0
                              && !first.input_cuda.empty() && !first.output_cuda.empty() && !first.inplace_cuda.empty()
                              && !second.input_cuda.empty() && !second.output_cuda.empty() && !second.inplace_cuda.empty()
                              && cpu->forward_inplace(first.expected, opt) == 0
                              && cpu->forward_inplace(second.expected, opt) == 0;
        ++ready;
        while (ready.load() < 2)
            std::this_thread::yield();

        // Submit four calls on this thread before any CUDA readback or free.
        if (prepared && first.run(*cuda, opt) == 0 && second.run(*cuda, opt) == 0
            && first.check() == 0 && second.check() == 0)
            results[index] = 0;
    };

    std::thread first(worker, 0);
    std::thread second(worker, 1);
    first.join();
    second.join();
    if (results[0] != 0 || results[1] != 0)
    {
        fprintf(stderr, "LRN concurrent calls failed\n");
        return -1;
    }
    return 0;
}

static int test_lrn_device_switch(int first_device, int device_count)
{
    if (device_count < 2)
    {
        fprintf(stdout, "LRN device-switch regression requires two visible CUDA devices (found %d)\n", device_count);
        return 0;
    }

    const int second_device = (first_device + 1) % device_count;
    const ncnn::Mat input = RandomMat(23, 13, 9);
    int ret = test_lrn_cuda_case("device-switch-initial", input, 1, 9, 1.f, 0.75f, 1.f);
    if (ret == 0 && ncnn::cudaSetDevice(second_device) == ncnn::cudaSuccess)
        ret = test_lrn_cuda_case("device-switch-second", input, 1, 9, 1.f, 0.75f, 1.f);
    else
        ret = -1;
    if (ncnn::cudaSetDevice(first_device) != ncnn::cudaSuccess || ret != 0)
        return -1;
    return test_lrn_cuda_case("device-switch-restored", input, 1, 9, 1.f, 0.75f, 1.f);
}

static ncnn::Mat make_even_window_input()
{
    ncnn::Mat input(1, 1, 5);
    for (int q = 0; q < 5; q++)
        input.channel(q)[0] = 0.25f + q * 0.5f;
    return input;
}

#endif // NCNN_CUDA

int main()
{
    SRAND(7767517);

#if NCNN_CUDA
    int device_count = 0;
    int device = 0;
    if (ncnn::cudaGetDeviceCount(&device_count) != ncnn::cudaSuccess || device_count == 0
        || ncnn::cudaGetDevice(&device) != ncnn::cudaSuccess)
    {
        fprintf(stderr, "LRN test requires a CUDA device\n");
        return 1;
    }

    return 0
           || test_lrn_cuda_case("within-original-regression", RandomMat(11, 7, 12),
                                 1, 1, 0.6f, 0.4f, 2.4f)
           || test_lrn_cuda_case("across-odd", RandomMat(17, 9, 12),
                                 0, 5, 0.7f, 0.6f, 0.3f)
           || test_lrn_cuda_case("across-even", make_even_window_input(),
                                 0, 4, 0.9f, 0.75f, 1.2f)
           || test_lrn_cuda_case("within-odd-cross-tile", RandomMat(37, 29, 7),
                                 1, 3, 0.8f, 0.65f, 0.4f)
           || test_lrn_cuda_case("within-even-cross-tile", RandomMat(37, 29, 5),
                                 1, 4, 0.75f, 0.7f, 0.5f)
           || test_lrn_cuda_case("across-minimal", RandomMat(1, 1, 3),
                                 0, 2, 0.6f, 0.5f, 0.4f)
           || test_lrn_cuda_case("within-minimal", RandomMat(1, 1, 2),
                                 1, 1, 0.5f, 0.8f, 0.6f)
           || test_lrn_cuda_case("across-wide-even", RandomMat(5, 3, 19),
                                 0, 40, 1.f, 0.75f, 1.f)
           || test_lrn_cuda_case("across-two-warps", RandomMat(9, 3, 769),
                                 0, 17, 0.6f, 0.5f, 1.f)
           || test_lrn_cuda_case("across-one-warp", RandomMat(23, 3, 1537),
                                 0, 64, 1.f, 0.75f, 1.f)
           || test_lrn_cuda_case("across-workspace", RandomMat(7, 3, 3073),
                                 0, 65, 1.f, 0.75f, 1.f)
           || test_lrn_cuda_case("within-wide-odd", RandomMat(17, 13, 7),
                                 1, 33, 0.7f, 0.5f, 1.f)
           || test_lrn_cuda_case("within-wide-even", RandomMat(13, 17, 7),
                                 1, 32, 0.7f, 0.5f, 1.f)
           || test_lrn_cuda_case("across-vector", RandomMat(19),
                                 0, 4, 1.f, 0.75f, 1.f)
           || test_lrn_cuda_case("within-matrix", RandomMat(9, 7),
                                 1, 3, 1.f, 0.75f, 1.f)
           || test_lrn_cuda_case("within-depth-planes", RandomMat(11, 7, 3, 5),
                                 1, 3, 1.f, 0.75f, 1.f)
           || test_lrn_cuda_case("within-large-plane", RandomMat(67, 65, 7),
                                 1, 3, 0.7f, 0.5f, 1.f)
           || test_lrn_perf_shapes()
           || test_lrn_concurrent(device)
           || test_lrn_device_switch(device, device_count);
#else
    return 0;
#endif
}
