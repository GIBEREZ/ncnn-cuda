// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_unaryop {

static const char* unaryop_name(int op_type)
{
    static const char* names[] = {
        "Abs", "Neg", "Floor", "Ceil", "Square", "Sqrt", "Rsqrt", "Exp",
        "Log", "Sin", "Cos", "Tan", "Asin", "Acos", "Atan", "Reciprocal",
        "Tanh", "Log10", "Round", "Trunc", "Sign", "Expm1", "Sinh", "Asinh",
        "Cosh", "Acosh", "Atanh", "Log1p"
    };
    return op_type >= 0 && op_type < 28 ? names[op_type] : "Unknown";
}

static void perf_unaryop(int op_type)
{
    const float value = op_type == 25 ? 1.5f : (op_type == 12 || op_type == 13 || op_type == 26 ? 0.5f : 0.75f);

    ncnn::ParamDict pd;
    pd.set(0, op_type);

    std::vector<ncnn::Mat> weights;

    perf_layer("UnaryOp", pd, weights, layer_perf::make_input(ncnn::Mat(56, 56, 64), 0.25f, value), "%s", unaryop_name(op_type));
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        for (int op_type = 0; op_type < 28; op_type++)
        {
            perf_unaryop(op_type);
        }
    });
}

} // namespace perf_cuda_unaryop

int main()
{
    return perf_cuda_unaryop::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
