// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

static const char* unaryop_name(int op_type)
{
    static const char* names[] = {
        "ABS", "NEG", "FLOOR", "CEIL", "SQUARE", "SQRT", "RSQRT",
        "EXP", "LOG", "SIN", "COS", "TAN", "ASIN", "ACOS", "ATAN",
        "RECIPROCAL", "TANH", "LOG10", "ROUND", "TRUNC", "SIGN",
        "EXPM1", "SINH", "ASINH", "COSH", "ACOSH", "ATANH", "LOG1P"
    };

    return names[op_type];
}

static float unaryop_perf_value(int op_type)
{
    if (op_type == 5 || op_type == 6 || op_type == 8 || op_type == 17)
        return 1.25f;
    if (op_type == 25)
        return 1.5f;
    if (op_type == 26)
        return 0.25f;
    if (op_type == 27)
        return 0.25f;
    if (op_type == 11 || op_type == 12 || op_type == 13)
        return 0.25f;

    return 0.01f;
}

static void perf_unaryop(const ncnn::Mat& a, int op_type)
{
    ncnn::ParamDict pd;
    pd.set(0, op_type);

    std::vector<ncnn::Mat> weights(0);

    perf_layer("UnaryOp", pd, weights, a, "op=%s", unaryop_name(op_type));
}

int main()
{
    for (int op_type = 0; op_type < 28; op_type++)
    {
        const float value = unaryop_perf_value(op_type);
        perf_unaryop(PerfMat(56, 56, 64, value), op_type);
    }

    perf_unaryop(PerfMat(15, 1.25f), 0);
    perf_unaryop(PerfMat(12, 15, 0.01f), 1);
    perf_unaryop(PerfMat(6, 5, 13, 0.01f), 4);
    perf_unaryop(PerfMat(3, 5, 2, 7, 0.25f), 9);

    return 0;
}
