// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

static int test_crop(const std::vector<ncnn::Mat>& inputs, const char* starts_expr, const char* ends_expr, const char* axes_expr)
{
    ncnn::ParamDict pd;
    pd.set(19, std::string(starts_expr));
    pd.set(20, std::string(ends_expr));
    pd.set(21, std::string(axes_expr));

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_packing_layout = false;

    const int ret = test_layer_opt("Crop", pd, std::vector<ncnn::Mat>(), opt, inputs, 1, 0.001, TEST_LAYER_DISABLE_AUTO_INPUT_CASTING);
    if (ret != 0)
    {
        fprintf(stderr, "test_crop failed inputs=%zu starts_expr=%s ends_expr=%s axes_expr=%s\n",
                inputs.size(), starts_expr, ends_expr, axes_expr);
        for (size_t i = 0; i < inputs.size(); i++)
        {
            fprintf(stderr, "input[%zu] dims=%d (%d %d %d %d)\n", i, inputs[i].dims, inputs[i].w, inputs[i].h, inputs[i].d, inputs[i].c);
        }
    }

    return ret;
}

#if NCNN_CUDA

static int test_crop(const ncnn::Mat& input, const ncnn::Mat& crop_params)
{
    ncnn::ParamDict pd;
    pd.set(0, -233);

    std::vector<ncnn::Mat> inputs(2);
    inputs[0] = input;
    inputs[1] = crop_params;

    ncnn::Option opt;
    opt.num_threads = 1;
    opt.use_packing_layout = false;

    const int ret = test_layer_opt("Crop", pd, std::vector<ncnn::Mat>(), opt, inputs, 1, 0.001, TEST_LAYER_DISABLE_AUTO_INPUT_CASTING);
    if (ret != 0)
    {
        fprintf(stderr, "test_crop failed parameter reference input dims=%d (%d %d %d %d)\n",
                input.dims, input.w, input.h, input.d, input.c);
    }

    return ret;
}

static ncnn::Mat crop_param_mat(const int* values, int count)
{
    ncnn::Mat m(count);
    int* p = m;
    for (int i = 0; i < count; i++)
        p[i] = values[i];
    return m;
}

#endif // NCNN_CUDA

int main()
{
    SRAND(776757);

#if NCNN_CUDA
    {
        ncnn::Layer* crop_cuda = ncnn::create_layer_cuda("Crop");
        if (!crop_cuda)
        {
            fprintf(stderr, "Crop CUDA layer is not registered by name, index=%d\n", ncnn::layer_to_index("Crop"));
            return -1;
        }
        delete crop_cuda;

        crop_cuda = ncnn::create_layer_cuda(ncnn::layer_to_index("Crop"));
        if (!crop_cuda)
        {
            fprintf(stderr, "Crop CUDA layer is not registered by index\n");
            return -1;
        }
        delete crop_cuda;
    }
#endif // NCNN_CUDA

#if NCNN_CUDA
    {
        const int values[5] = {3, 5, 0, 11, 13};
        if (test_crop(RandomMat(19, 21), crop_param_mat(values, 5)))
            return -1;
    }

    {
        const int values[8] = {2, 3, 4, 5, 9, 10, 6, 7};
        if (test_crop(RandomMat(17, 18, 14, 19), crop_param_mat(values, 8)))
            return -1;
    }
#endif // NCNN_CUDA

    {
        std::vector<ncnn::Mat> inputs(3);
        inputs[0] = RandomMat(5376, 160);
        inputs[1] = RandomMat(5120, 16);
        inputs[2] = RandomMat(96, 96);

        if (test_crop(inputs, "1h", "+(1h,2h)", "0"))
            return -1;
    }

    {
        std::vector<ncnn::Mat> inputs(2);
        inputs[0] = RandomMat(3072, 70);
        inputs[1] = RandomMat(48, 64);

        if (test_crop(inputs, "0", "1h", "0"))
            return -1;
    }

    {
        std::vector<ncnn::Mat> inputs(2);
        inputs[0] = RandomMat(3071, 65);
        inputs[1] = RandomMat(48, 63);

        if (test_crop(inputs, "1", "1h", "0"))
            return -1;
    }

    return 0;
}
