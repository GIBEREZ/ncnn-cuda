// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "runner.h"

#if NCNN_CUDA
#include "test_suites.inc"

int main(int argc, char** argv)
{
    return cuda_test::run_suites(argc, argv, cuda_test::Mode::test, suites);
}
#endif // NCNN_CUDA
