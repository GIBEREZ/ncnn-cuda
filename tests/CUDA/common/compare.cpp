// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "layer_case.h"

#if NCNN_CUDA
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace cuda_test {
using namespace ncnn;

static bool same_shape(const Mat& m, const Mat& ref)
{
    return !m.empty() && !ref.empty() && m.n == ref.n && m.dims == ref.dims && m.w == ref.w && m.h == ref.h &&
           m.d == ref.d && m.c == ref.c && m.elemsize == ref.elemsize && m.elempack == ref.elempack;
}

static bool exact_output(const LayerCase& c)
{
    const std::string_view layer(c.layer);
    if (layer == "GridSample") return c.params.get(0, 1) == 2;
    if (layer == "Embed") return !c.params.get(2, 0) && !quantized_model(layer, c.params);
    return named(layer, {"Input", "CopyTo", "Diag", "Squeeze", "ExpandDims", "Flip", "Threshold",
                         "ArgMax", "Cast", "Concat", "Crop", "DeepCopy", "Flatten", "MemoryData", "Noop", "Packing",
                         "Padding", "Permute", "PixelShuffle", "Quantize", "Reorg", "Requantize", "Reshape", "ShuffleChannel",
                         "Slice", "Split", "Tile", "Unfold"});
}

bool matches(const Mat& m, const Mat& ref, const LayerCase& c, float* max_abs_error, bool exact)
{
    if (ref.empty() && std::string_view(c.layer) == "Diag")
        return m.empty();
    if (!same_shape(m, ref))
    {
        std::fprintf(stderr, "%s output: actual dims=%d [%d,%d,%d,%d] bytes=%zu pack=%d; expected dims=%d [%d,%d,%d,%d] bytes=%zu pack=%d\n",
                     c.layer, m.dims, m.w, m.h, m.d, m.c, m.elemsize, m.elempack,
                     ref.dims, ref.w, ref.h, ref.d, ref.c, ref.elemsize, ref.elempack);
        return false;
    }

    const size_t spatial = (size_t)m.w * m.h * m.d;
    if (exact || exact_output(c) || m.elembits() == 8)
    {
        const size_t bytes = spatial * m.elemsize;
        for (int q = 0; q < m.c; q++)
        {
            const unsigned char* actual = static_cast<const unsigned char*>(m.data) + q * m.cstep * m.elemsize;
            const unsigned char* expected = static_cast<const unsigned char*>(ref.data) + q * ref.cstep * ref.elemsize;
            if (std::memcmp(actual, expected, bytes) != 0)
            {
                const size_t offset = std::mismatch(actual, actual + bytes, expected).first - actual;
                std::fprintf(stderr, "%s channel=%d byte=%zu actual=%02x expected=%02x\n", c.layer, q, offset,
                             (unsigned)actual[offset], (unsigned)expected[offset]);
                return false;
            }
        }
        return true;
    }

    const bool narrow = m.elembits() == 16;
    if (!narrow && m.elembits() != 32) return false;
    auto value = [&](const unsigned char* data, size_t i) {
        if (!narrow) return reinterpret_cast<const float*>(data)[i];
        const unsigned short bits = reinterpret_cast<const unsigned short*>(data)[i];
        return c.precision == Precision::bf16 ? bfloat16_to_float32(bits) : float16_to_float32(bits);
    };
    const float tolerance = narrow ? (c.precision == Precision::bf16 ? 0.01f : 0.002f) : 0.001f;
    for (int q = 0; q < m.c; ++q)
    {
        const auto* actual = static_cast<const unsigned char*>(m.data) + q * m.cstep * m.elemsize;
        const auto* expected = static_cast<const unsigned char*>(ref.data) + q * ref.cstep * ref.elemsize;
        for (size_t i = 0; i < spatial * m.elempack; ++i)
        {
            const float x = value(actual, i), y = value(expected, i);
            if (x == y) continue;
            if (max_abs_error) *max_abs_error = std::max(*max_abs_error, std::fabs(x - y));
            if (!std::isfinite(x) || !std::isfinite(y) || std::fabs(x - y) > tolerance * std::max(1.f, std::fabs(y)))
            {
                std::fprintf(stderr, "%s channel=%d index=%zu actual=%.9g expected=%.9g\n", c.layer, q, i, x, y);
                return false;
            }
        }
    }
    return true;
}

} // namespace cuda_test
#endif // NCNN_CUDA
