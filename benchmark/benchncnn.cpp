// Copyright 2018 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include <float.h>
#include <stdio.h>
#include <string.h>

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#endif

#include "benchmark.h"
#include "cpu.h"
#include "datareader.h"
#include "net.h"
#include "gpu.h"

#if NCNN_CUDA
#include "command.h"
#endif // NCNN_CUDA

#include "benchncnn_param_data.h"

#ifndef NCNN_SIMPLESTL
#include <vector>
#endif

class DataReaderFromEmpty : public ncnn::DataReader
{
public:
    virtual int scan(const char* format, void* p) const
    {
        return 0;
    }
    virtual size_t read(void* buf, size_t size) const
    {
        memset(buf, 0, size);
        return size;
    }
};

static int g_warmup_loop_count = 8;
static int g_loop_count = 4;
static bool g_enable_cooling_down = true;

static ncnn::UnlockedPoolAllocator g_blob_pool_allocator;
static ncnn::PoolAllocator g_workspace_pool_allocator;

#if NCNN_VULKAN
static ncnn::VulkanDevice* g_vkdev = 0;
static ncnn::VkAllocator* g_blob_vkallocator = 0;
static ncnn::VkAllocator* g_staging_vkallocator = 0;
#endif // NCNN_VULKAN

#if NCNN_CUDA
static int init_cuda(int gpu_device, ncnn::Option& opt)
{
    using namespace ncnn;

    cudaError_t status = cudaSetDevice(gpu_device);
    if (status != cudaSuccess)
    {
        fprintf(stderr, "failed to select CUDA device %d: %s\n", gpu_device, cudaGetErrorString(status));
        return -1;
    }

    cudaDeviceProp props = {};
    status = get_cuda_device_properties(gpu_device, props);
    if (status != cudaSuccess)
    {
        fprintf(stderr, "failed to query CUDA device %d: %s\n", gpu_device, cudaGetErrorString(status));
        return -1;
    }

    const bool int8_storage = cuda_support_int8_storage(props);
    const bool int8_arithmetic = cuda_support_int8_arithmetic(props);

    // Keep the floating-point benchmark in FP32. Quantized models retain INT8.
    opt.use_packing_layout = false;
    opt.use_fp16_packed = opt.use_fp16_storage = opt.use_fp16_arithmetic = opt.use_fp16_uniform = false;
    opt.use_bf16_packed = opt.use_bf16_storage = false;
    opt.use_int8_packed = opt.use_int8_uniform = false;
    opt.use_int8_storage = int8_storage;
    opt.use_int8_arithmetic = int8_arithmetic;

    // Report CUDA capabilities separately from the options requested for this run.
    fprintf(stderr, "[%d %s]  backend=CUDA  cc=%d.%d  sm-count=%d  async-engines=%d  concurrent-kernels=%d\n",
            gpu_device, props.name, props.major, props.minor, props.multiProcessorCount, props.asyncEngineCount, props.concurrentKernels);
    fprintf(stderr, "[%d %s]  device  fp16-s/a=%d/%d  int8-s/a=%d/%d\n",
            gpu_device, props.name, cuda_support_fp16_storage(props), cuda_support_fp16_arithmetic(props), int8_storage, int8_arithmetic);
    fprintf(stderr, "[%d %s]  warp=%d  max-threads/block=%d  max-threads/sm=%d  shared-mem/block=%zu KiB\n",
            gpu_device, props.name, props.warpSize, props.maxThreadsPerBlock, props.maxThreadsPerMultiProcessor, props.sharedMemPerBlock / 1024);
    fprintf(stderr, "[%d %s]  options  float=FP32  fp16-p/s/u/a=%d/%d/%d/%d  int8-p/s/u/a=%d/%d/%d/%d  bf16-p/s=%d/%d\n",
            gpu_device, props.name,
            opt.use_fp16_packed, opt.use_fp16_storage, opt.use_fp16_uniform, opt.use_fp16_arithmetic,
            opt.use_int8_packed, opt.use_int8_storage, opt.use_int8_uniform, opt.use_int8_arithmetic,
            opt.use_bf16_packed, opt.use_bf16_storage);

    return 0;
}
#endif // NCNN_CUDA

void benchmark(const char* comment, const std::vector<ncnn::Mat>& _in, const ncnn::Option& opt, const char* model_param_data = NULL)
{
    g_blob_pool_allocator.clear();
    g_workspace_pool_allocator.clear();

#if NCNN_VULKAN
    if (opt.use_vulkan_compute)
    {
        g_blob_vkallocator->clear();
        g_staging_vkallocator->clear();
    }
#endif // NCNN_VULKAN

    ncnn::Net net;

    net.opt = opt;

#if NCNN_VULKAN
    if (net.opt.use_vulkan_compute)
    {
        net.set_vulkan_device(g_vkdev);
    }
#endif // NCNN_VULKAN

    if (model_param_data)
    {
        net.load_param_mem(model_param_data);
    }
    else
    {
        net.load_param(comment);
    }

    DataReaderFromEmpty dr;
    net.load_model(dr);

    const std::vector<const char*>& input_names = net.input_names();
    const std::vector<const char*>& output_names = net.output_names();

    if (g_enable_cooling_down)
    {
        // sleep 10 seconds for cooling down SOC  :(
        ncnn::sleep(10 * 1000);
    }

    if (input_names.size() > _in.size())
    {
        fprintf(stderr, "input %zu tensors while model has %zu inputs\n", _in.size(), input_names.size());
        return;
    }

    // initialize input
    for (size_t j = 0; j < input_names.size(); ++j)
    {
        ncnn::Mat in = _in[j];
        in.fill(0.01f);
    }

    // warm up
    for (int i = 0; i < g_warmup_loop_count; i++)
    {
        ncnn::Extractor ex = net.create_extractor();
        for (size_t j = 0; j < input_names.size(); ++j)
        {
            ncnn::Mat in = _in[j];
            ex.input(input_names[j], in);
        }

        for (size_t j = 0; j < output_names.size(); ++j)
        {
            ncnn::Mat out;
            ex.extract(output_names[j], out);
        }
    }

    double time_min = DBL_MAX;
    double time_max = -DBL_MAX;
    double time_avg = 0;

    for (int i = 0; i < g_loop_count; i++)
    {
        double start = ncnn::get_current_time();
        {
            ncnn::Extractor ex = net.create_extractor();
            for (size_t j = 0; j < input_names.size(); ++j)
            {
                ncnn::Mat in = _in[j];
                ex.input(input_names[j], in);
            }

            for (size_t j = 0; j < output_names.size(); ++j)
            {
                ncnn::Mat out;
                ex.extract(output_names[j], out);
            }
        }

        double end = ncnn::get_current_time();

        double time = end - start;

        time_min = std::min(time_min, time);
        time_max = std::max(time_max, time);
        time_avg += time;
    }

    time_avg /= g_loop_count;

    fprintf(stderr, "%20s  min = %7.2f  max = %7.2f  avg = %7.2f\n", comment, time_min, time_max, time_avg);
}

void benchmark(const char* comment, const ncnn::Mat& _in, const ncnn::Option& opt, const char* model_param_data = NULL)
{
    std::vector<ncnn::Mat> inputs;
    inputs.push_back(_in);
    return benchmark(comment, inputs, opt, model_param_data);
}

void show_usage()
{
    fprintf(stderr, "Usage: benchncnn [loop count] [num threads] [powersave] [gpu device] [cooling down] [(key=value)...]\n");
#if NCNN_CUDA
    fprintf(stderr, "  gpu device: -1 for CPU, 0 for CUDA\n");
    fprintf(stderr, "  CUDA defaults to FP32 for floating-point models and INT8 for quantized models\n");
    fprintf(stderr, "  fp32=1 or FP32=1 (also accepts fp32 or FP32)\n");
    fprintf(stderr, "  device = capabilities, options = benchmark settings, p/s/u/a = packed/storage/uniform/arithmetic\n");
#endif // NCNN_CUDA
    fprintf(stderr, "  param=model.param\n");
    fprintf(stderr, "  shape=[227,227,3],...\n");
}

static std::vector<ncnn::Mat> parse_shape_list(char* s)
{
    std::vector<std::vector<int> > shapes;
    std::vector<ncnn::Mat> mats;

    char* pch = strtok(s, "[]");
    while (pch != NULL)
    {
        // parse a,b,c
        int v;
        int nconsumed = 0;
        int nscan = sscanf(pch, "%d%n", &v, &nconsumed);
        if (nscan == 1)
        {
            // ok we get shape
            pch += nconsumed;

            std::vector<int> s;
            s.push_back(v);

            nscan = sscanf(pch, ",%d%n", &v, &nconsumed);
            while (nscan == 1)
            {
                pch += nconsumed;

                s.push_back(v);

                nscan = sscanf(pch, ",%d%n", &v, &nconsumed);
            }

            // shape end
            shapes.push_back(s);
        }

        pch = strtok(NULL, "[]");
    }

    for (size_t i = 0; i < shapes.size(); ++i)
    {
        const std::vector<int>& shape = shapes[i];
        switch (shape.size())
        {
        case 4:
            mats.push_back(ncnn::Mat(shape[0], shape[1], shape[2], shape[3]));
            break;
        case 3:
            mats.push_back(ncnn::Mat(shape[0], shape[1], shape[2]));
            break;
        case 2:
            mats.push_back(ncnn::Mat(shape[0], shape[1]));
            break;
        case 1:
            mats.push_back(ncnn::Mat(shape[0]));
            break;
        default:
            fprintf(stderr, "unsupported input shape size %zu\n", shape.size());
            break;
        }
    }
    return mats;
}

int main(int argc, char** argv)
{
    int loop_count = 4;
    int num_threads = ncnn::get_physical_big_cpu_count();
    int powersave = 2;
    int gpu_device = -1;
    int cooling_down = 1;
    char* model = 0;
    std::vector<ncnn::Mat> inputs;

    for (int i = 1; i < argc; i++)
    {
        if (argv[i][0] == '-' && argv[i][1] == 'h')
        {
            show_usage();
            return -1;
        }

        if (strcmp(argv[i], "--help") == 0)
        {
            show_usage();
            return -1;
        }
    }

    if (argc >= 2)
    {
        loop_count = atoi(argv[1]);
    }
    if (argc >= 3)
    {
        num_threads = atoi(argv[2]);
    }
    if (argc >= 4)
    {
        powersave = atoi(argv[3]);
    }
    if (argc >= 5)
    {
        gpu_device = atoi(argv[4]);
    }
    if (argc >= 6)
    {
        cooling_down = atoi(argv[5]);
    }

    for (int i = 6; i < argc; i++)
    {
        // key=value
        char* kv = argv[i];

        char* eqs = strchr(kv, '=');
        if (eqs == NULL)
        {
#if NCNN_CUDA
            if (gpu_device == 0)
            {
                if (strcmp(kv, "fp32") == 0 || strcmp(kv, "FP32") == 0)
                    continue;

                fprintf(stderr, "unrecognized CUDA benchmark option %s\n", kv);
                return -1;
            }
#endif // NCNN_CUDA
            fprintf(stderr, "unrecognized arg %s\n", kv);
            continue;
        }

        // split k v
        eqs[0] = '\0';
        const char* key = kv;
        char* value = eqs + 1;

#if NCNN_CUDA
        if (strcmp(key, "fp32") == 0 || strcmp(key, "FP32") == 0)
        {
            if (strcmp(value, "1") == 0)
                continue;

            fprintf(stderr, "invalid %s value %s (expected 1)\n", key, value);
            return -1;
        }
        if (gpu_device == 0 && strcmp(key, "param") != 0 && strcmp(key, "shape") != 0)
        {
            fprintf(stderr, "unrecognized CUDA benchmark option %s=%s\n", key, value);
            return -1;
        }
#endif // NCNN_CUDA
        if (strcmp(key, "param") == 0)
            model = value;
        if (strcmp(key, "shape") == 0)
            inputs = parse_shape_list(value);
    }

    if (model && inputs.empty())
    {
        fprintf(stderr, "input tensor shape empty!\n");
        return -1;
    }

#ifdef __EMSCRIPTEN__
    EM_ASM(
        FS.mkdir('/working');
        FS.mount(NODEFS, {root: '.'}, '/working'););
#endif // __EMSCRIPTEN__

    bool use_vulkan_compute = gpu_device != -1;

#if NCNN_CUDA
    if (loop_count <= 0)
    {
        fprintf(stderr, "benchmark requires a positive loop count\n");
        return -1;
    }

    const bool use_cuda = gpu_device != -1;
    if (use_cuda)
    {
        // The CUDA Mat extraction path in Net uses device 0.
        if (gpu_device != 0)
        {
            fprintf(stderr, "CUDA benchmark requires gpu device 0\n");
            return -1;
        }

        g_warmup_loop_count = 10;
        use_vulkan_compute = false;
    }
#endif // NCNN_CUDA
    g_enable_cooling_down = cooling_down != 0;

    g_loop_count = loop_count;

    g_blob_pool_allocator.set_size_compare_ratio(0.f);
    g_workspace_pool_allocator.set_size_compare_ratio(0.f);

#if NCNN_VULKAN
    if (use_vulkan_compute)
    {
        g_warmup_loop_count = 10;

        g_vkdev = ncnn::get_gpu_device(gpu_device);

        g_blob_vkallocator = new ncnn::VkBlobAllocator(g_vkdev);
        g_staging_vkallocator = new ncnn::VkStagingAllocator(g_vkdev);
    }
#endif // NCNN_VULKAN

    ncnn::set_cpu_powersave(powersave);

    ncnn::set_omp_dynamic(0);
    ncnn::set_omp_num_threads(num_threads);

    // default option
    ncnn::Option opt;
    opt.lightmode = true;
    opt.num_threads = num_threads;
    opt.blob_allocator = &g_blob_pool_allocator;
    opt.workspace_allocator = &g_workspace_pool_allocator;
#if NCNN_VULKAN
    opt.blob_vkallocator = g_blob_vkallocator;
    opt.workspace_vkallocator = g_blob_vkallocator;
    opt.staging_vkallocator = g_staging_vkallocator;
#endif // NCNN_VULKAN
    opt.use_winograd_convolution = true;
    opt.use_sgemm_convolution = true;
    opt.use_int8_inference = true;
    opt.use_vulkan_compute = use_vulkan_compute;
    opt.use_fp16_packed = true;
    opt.use_fp16_storage = true;
    opt.use_fp16_arithmetic = true;
    opt.use_int8_storage = true;
    opt.use_int8_arithmetic = true;
    opt.use_packing_layout = true;

#if NCNN_CUDA
    opt.use_cuda = use_cuda;
    if (use_cuda && init_cuda(gpu_device, opt) != 0)
        return -1;
#endif // NCNN_CUDA
    fprintf(stderr, "loop_count = %d\n", g_loop_count);
    fprintf(stderr, "num_threads = %d\n", num_threads);
    fprintf(stderr, "powersave = %d\n", ncnn::get_cpu_powersave());
    fprintf(stderr, "gpu_device = %d\n", gpu_device);
    fprintf(stderr, "cooling_down = %d\n", (int)g_enable_cooling_down);

    if (model != 0)
    {
        // run user defined benchmark
        benchmark(model, inputs, opt);
    }
    else
    {
        // run default cases
        benchmark("squeezenet", ncnn::Mat(227, 227, 3), opt, squeezenet_param_data);

        benchmark("squeezenet_int8", ncnn::Mat(227, 227, 3), opt, squeezenet_int8_param_data);

        benchmark("mobilenet", ncnn::Mat(224, 224, 3), opt, mobilenet_param_data);

        benchmark("mobilenet_int8", ncnn::Mat(224, 224, 3), opt, mobilenet_int8_param_data);

        benchmark("mobilenet_v2", ncnn::Mat(224, 224, 3), opt, mobilenet_v2_param_data);

        // benchmark("mobilenet_v2_int8", ncnn::Mat(224, 224, 3), opt, mobilenet_v2_int8_param_data);

        benchmark("mobilenet_v3", ncnn::Mat(224, 224, 3), opt, mobilenet_v3_param_data);

        benchmark("shufflenet", ncnn::Mat(224, 224, 3), opt, shufflenet_param_data);

        benchmark("shufflenet_v2", ncnn::Mat(224, 224, 3), opt, shufflenet_v2_param_data);

        benchmark("mnasnet", ncnn::Mat(224, 224, 3), opt, mnasnet_param_data);

        benchmark("proxylessnasnet", ncnn::Mat(224, 224, 3), opt, proxylessnasnet_param_data);

        benchmark("efficientnet_b0", ncnn::Mat(224, 224, 3), opt, efficientnet_b0_param_data);

        benchmark("efficientnetv2_b0", ncnn::Mat(224, 224, 3), opt, efficientnetv2_b0_param_data);

        benchmark("regnety_400m", ncnn::Mat(224, 224, 3), opt, regnety_400m_param_data);

        benchmark("blazeface", ncnn::Mat(128, 128, 3), opt, blazeface_param_data);

        benchmark("googlenet", ncnn::Mat(224, 224, 3), opt, googlenet_param_data);

        benchmark("googlenet_int8", ncnn::Mat(224, 224, 3), opt, googlenet_int8_param_data);

        benchmark("resnet18", ncnn::Mat(224, 224, 3), opt, resnet18_param_data);

        benchmark("resnet18_int8", ncnn::Mat(224, 224, 3), opt, resnet18_int8_param_data);

        benchmark("alexnet", ncnn::Mat(227, 227, 3), opt, alexnet_param_data);

        benchmark("vgg16", ncnn::Mat(224, 224, 3), opt, vgg16_param_data);

        benchmark("vgg16_int8", ncnn::Mat(224, 224, 3), opt, vgg16_int8_param_data);

        benchmark("resnet50", ncnn::Mat(224, 224, 3), opt, resnet50_param_data);

        benchmark("resnet50_int8", ncnn::Mat(224, 224, 3), opt, resnet50_int8_param_data);

        benchmark("squeezenet_ssd", ncnn::Mat(300, 300, 3), opt, squeezenet_ssd_param_data);

        benchmark("squeezenet_ssd_int8", ncnn::Mat(300, 300, 3), opt, squeezenet_ssd_int8_param_data);

        benchmark("mobilenet_ssd", ncnn::Mat(300, 300, 3), opt, mobilenet_ssd_param_data);

        benchmark("mobilenet_ssd_int8", ncnn::Mat(300, 300, 3), opt, mobilenet_ssd_int8_param_data);

        benchmark("mobilenet_yolo", ncnn::Mat(416, 416, 3), opt, mobilenet_yolo_param_data);

        benchmark("mobilenetv2_yolov3", ncnn::Mat(352, 352, 3), opt, mobilenetv2_yolov3_param_data);

        benchmark("yolov4-tiny", ncnn::Mat(416, 416, 3), opt, yolov4_tiny_param_data);

        benchmark("nanodet_m", ncnn::Mat(320, 320, 3), opt, nanodet_m_param_data);

        benchmark("yolo-fastest-1.1", ncnn::Mat(320, 320, 3), opt, yolo_fastest_1_1_param_data);

        benchmark("yolo-fastestv2", ncnn::Mat(352, 352, 3), opt, yolo_fastestv2_param_data);

        benchmark("vision_transformer", ncnn::Mat(384, 384, 3), opt, vision_transformer_param_data);

        benchmark("FastestDet", ncnn::Mat(352, 352, 3), opt, FastestDet_param_data);
    }
#if NCNN_VULKAN
    delete g_blob_vkallocator;
    delete g_staging_vkallocator;
#endif // NCNN_VULKAN

    return 0;
}
