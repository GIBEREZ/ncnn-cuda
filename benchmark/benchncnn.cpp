// Copyright 2018 Tencent
// SPDX-License-Identifier: BSD-3-Clause
//
// CUDA implementation by GIBEREZ.

#include <float.h>
#include <stdio.h>
#include <string.h>

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#endif

#include "platform.h"
#if NCNN_CUDA
#include <cuda_runtime_api.h>
#endif // NCNN_CUDA

#include "benchmark.h"
#include "cpu.h"
#include "datareader.h"
#include "net.h"
#include "gpu.h"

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
static void benchmark_cuda(const char* comment, const std::vector<ncnn::Mat>& inputs, ncnn::Net& net, const char* model_param_data)
{
    if (model_param_data && strstr(comment, "_int8"))
    {
        fprintf(stderr, "%20s  skipped (INT8 inference disabled)\n", comment);
        return;
    }

    int ret = model_param_data ? net.load_param_mem(model_param_data) : net.load_param(comment);
    if (ret != 0)
    {
        fprintf(stderr, "%20s  failed (load_param: %d)\n", comment, ret);
        return;
    }

    DataReaderFromEmpty dr;
    ret = net.load_model(dr);
    if (ret != 0)
    {
        fprintf(stderr, "%20s  failed (load_model: %d)\n", comment, ret);
        return;
    }

    const std::vector<const char*>& input_names = net.input_names();
    const std::vector<const char*>& output_names = net.output_names();

    if (g_enable_cooling_down)
        ncnn::sleep(10 * 1000);

    if (input_names.size() > inputs.size() || output_names.empty())
    {
        fprintf(stderr, "%20s  failed (invalid model inputs or outputs)\n", comment);
        return;
    }

    for (size_t j = 0; j < input_names.size(); j++)
    {
        ncnn::Mat in = inputs[j];
        in.fill(0.01f);
    }

    double time_min = DBL_MAX;
    double time_max = -DBL_MAX;
    double time_avg = 0;

    for (int i = -g_warmup_loop_count; i < g_loop_count; i++)
    {
        const double start = i < 0 ? 0.0 : ncnn::get_current_time();
        {
            ncnn::Extractor ex = net.create_extractor();
            for (size_t j = 0; j < input_names.size(); j++)
            {
                ret = ex.input(input_names[j], inputs[j]);
                if (ret != 0)
                {
                    fprintf(stderr, "%20s  failed (input %s: %d)\n", comment, input_names[j], ret);
                    return;
                }
            }

            for (size_t j = 0; j < output_names.size(); j++)
            {
                ncnn::Mat out;
                ret = ex.extract(output_names[j], out);
                if (ret != 0)
                {
                    fprintf(stderr, "%20s  failed (extract %s: %d)\n", comment, output_names[j], ret);
                    return;
                }
            }
        }

        const cudaError_t status = cudaDeviceSynchronize();
        if (status != cudaSuccess)
        {
            fprintf(stderr, "%20s  failed (CUDA synchronization: %s)\n", comment, cudaGetErrorString(status));
            return;
        }

        if (i < 0)
            continue;

        const double time = ncnn::get_current_time() - start;
        time_min = std::min(time_min, time);
        time_max = std::max(time_max, time);
        time_avg += time;
    }

    time_avg /= g_loop_count;

    fprintf(stderr, "%20s  min = %7.2f  max = %7.2f  avg = %7.2f\n", comment, time_min, time_max, time_avg);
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

#if NCNN_CUDA
    if (opt.use_cuda)
    {
        benchmark_cuda(comment, _in, net, model_param_data);
        return;
    }
#endif // NCNN_CUDA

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
    fprintf(stderr, "  fp32=1 (CUDA)\n");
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
            fprintf(stderr, "unrecognized arg %s\n", kv);
            continue;
        }

        // split k v
        eqs[0] = '\0';
        const char* key = kv;
        char* value = eqs + 1;

#if NCNN_CUDA
        if (strcmp(key, "fp32") == 0 && strcmp(value, "1") != 0)
        {
            fprintf(stderr, "CUDA benchmark supports fp32=1\n");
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
    const bool use_cuda = gpu_device != -1;
    if (use_cuda)
    {
        // The CUDA Mat extraction path in Net uses device 0.
        if (gpu_device != 0 || loop_count <= 0)
        {
            fprintf(stderr, "CUDA benchmark requires gpu device 0 and a positive loop count\n");
            return -1;
        }

        const cudaError_t status = cudaSetDevice(gpu_device);
        if (status != cudaSuccess)
        {
            fprintf(stderr, "failed to select CUDA device %d: %s\n", gpu_device, cudaGetErrorString(status));
            return -1;
        }

        cudaDeviceProp device_properties = {};
        if (cudaGetDeviceProperties(&device_properties, gpu_device) == cudaSuccess)
        {
            fprintf(stderr, "[%d %s]  queueC=n/a  queueT=n/a  prefer-slm=n/a  rebar=n/a  r-score=n/a  async-engines=%d  concurrent-kernels=%d\n",
                    gpu_device, device_properties.name, device_properties.asyncEngineCount, device_properties.concurrentKernels);
            fprintf(stderr, "[%d %s]  fp16-p/s/u/a=n/a  int8-p/s/u/a=n/a  bf16-p/s=n/a  benchmark-precision=fp32\n",
                    gpu_device, device_properties.name);
            fprintf(stderr, "[%d %s]  subgroup=%d(%d~%d)  ops=n/a  max-threads/block=%d\n",
                    gpu_device, device_properties.name, device_properties.warpSize, device_properties.warpSize,
                    device_properties.warpSize, device_properties.maxThreadsPerBlock);
            fprintf(stderr, "[%d %s]  fp16-cm=n/a  int8-cm=n/a  bf16-cm=n/a  fp8-cm=n/a  fp6-cm=n/a  fp4-cm=n/a  cc=%d.%d\n",
                    gpu_device, device_properties.name, device_properties.major, device_properties.minor);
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
    if (use_cuda)
    {
        opt.use_packing_layout = false;
        opt.use_fp16_packed = opt.use_fp16_storage = opt.use_fp16_arithmetic = opt.use_fp16_uniform = false;
        opt.use_bf16_packed = opt.use_bf16_storage = false;
        opt.use_int8_packed = opt.use_int8_storage = opt.use_int8_arithmetic = opt.use_int8_uniform = false;
        opt.use_int8_inference = false;
        fprintf(stderr, "fp32 = 1\n");
    }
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
