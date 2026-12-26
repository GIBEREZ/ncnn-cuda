// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CUDA_TEST_STREAM_CHECK_H
#define NCNN_CUDA_TEST_STREAM_CHECK_H

#include "backend.h"

#if NCNN_CUDA
namespace cuda_test {

int check_relu_streams(Precision precision);

} // namespace cuda_test
#endif // NCNN_CUDA

#endif // NCNN_CUDA_TEST_STREAM_CHECK_H
