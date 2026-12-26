// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_unaryop {

using namespace cuda_test;

extern const char layer[] = "UnaryOp";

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

    perf_layer(layer, pd, weights, make_input(ncnn::Mat(56, 56, 64), 0.25f, value), "%s", unaryop_name(op_type));
}

int run()
{
    for (int op_type = 0; op_type < 28; op_type++)
    {
        perf_unaryop(op_type);
    }
    return 0;
}

} // namespace perf_cuda_unaryop
#endif // NCNN_CUDA
