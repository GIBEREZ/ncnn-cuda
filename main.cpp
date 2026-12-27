// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "net.h"

#if NCNN_CUDA
#include <filesystem>

int main()
{
    ncnn::Net net;
    net.opt.use_cuda = true;

    const auto models = std::filesystem::path(__FILE__).parent_path() / "examples";
    if (net.load_param((models / "squeezenet_v1.1.param").c_str()) ||
        net.load_model((models / "squeezenet_v1.1.bin").c_str()))
        return -1;

    ncnn::Mat in(224, 224, 3);
    in.fill(0.f);

    ncnn::Extractor ex = net.create_extractor();
    if (ex.input("data", in))
        return -1;

    ncnn::Mat out;
    return ex.extract("prob", out);
}
#endif // NCNN_CUDA
