// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "permute_cuda.h"

namespace ncnn {

static const int axis_permutations_2d[2][2] = {
    {0, 1},
    {1, 0}
};

static const int axis_permutations_3d[6][3] = {
    {0, 1, 2},
    {1, 0, 2},
    {0, 2, 1},
    {2, 0, 1},
    {1, 2, 0},
    {2, 1, 0}
};

static const int axis_permutations_4d[24][4] = {
    {0, 1, 2, 3},
    {1, 0, 2, 3},
    {0, 2, 1, 3},
    {2, 0, 1, 3},
    {1, 2, 0, 3},
    {2, 1, 0, 3},
    {0, 1, 3, 2},
    {1, 0, 3, 2},
    {0, 3, 1, 2},
    {3, 0, 1, 2},
    {1, 3, 0, 2},
    {3, 1, 0, 2},
    {0, 2, 3, 1},
    {2, 0, 3, 1},
    {0, 3, 2, 1},
    {3, 0, 2, 1},
    {2, 3, 0, 1},
    {3, 2, 0, 1},
    {1, 2, 3, 0},
    {2, 1, 3, 0},
    {1, 3, 2, 0},
    {3, 1, 2, 0},
    {2, 3, 1, 0},
    {3, 2, 1, 0}
};

Permute_cuda::Permute_cuda()
{
    one_blob_only = true;
    support_inplace = false;
    support_cuda = true;
}

int Permute_cuda::forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& /*opt*/) const
{
    const int dims = bottom_blob.dims;

    if (dims == 1 || order_type == 0)
    {
        top_blob = bottom_blob;
        return 0;
    }

    int input_shape[4] = {bottom_blob.w, bottom_blob.h, bottom_blob.d, bottom_blob.c};
    if (dims == 3)
        input_shape[2] = bottom_blob.c;

    int output_shape[4] = {0, 0, 0, 0};

    if (dims == 2)
    {
        if (order_type < 0 || order_type >= 2)
            return -1;

        output_shape[0] = input_shape[axis_permutations_2d[order_type][0]];
        output_shape[1] = input_shape[axis_permutations_2d[order_type][1]];
    }
    else if (dims == 3)
    {
        if (order_type < 0 || order_type >= 6)
            return -1;

        for (int i = 0; i < 3; i++)
            output_shape[i] = input_shape[axis_permutations_3d[order_type][i]];
    }
    else if (dims == 4)
    {
        if (order_type < 0 || order_type >= 24)
            return -1;

        for (int i = 0; i < 4; i++)
            output_shape[i] = input_shape[axis_permutations_4d[order_type][i]];
    }
    else
    {
        return -1;
    }

    const int outw = output_shape[0];
    const int outh = output_shape[1];
    const int outd = dims == 4 ? output_shape[2] : 1;
    const int outc = dims == 2 ? 1 : (dims == 3 ? output_shape[2] : output_shape[3]);

    const bool reuse_output = top_blob.dims == dims && top_blob.w == outw && top_blob.h == outh
                              && top_blob.d == outd && top_blob.c == outc
                              && top_blob.elemsize == bottom_blob.elemsize;

    if (!reuse_output)
    {
        if (dims == 2)
            top_blob.create(outw, outh, bottom_blob.elemsize);
        else if (dims == 3)
            top_blob.create(outw, outh, outc, bottom_blob.elemsize);
        else
            top_blob.create(outw, outh, outd, outc, bottom_blob.elemsize);
    }

    if (top_blob.empty())
        return -100;

    return forward_cuda(bottom_blob, top_blob);
}

} // namespace ncnn
