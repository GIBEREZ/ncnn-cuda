// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "slice_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>
#include <stdint.h>

namespace ncnn {

    namespace {

        // Pass a small group of outputs by value, without uploading a device
        // pointer table or retaining any device memory in the layer.
        const int max_outputs = 4;

        struct SliceRegion
        {
            const void* src;
            void* dst;
            unsigned count;
            unsigned plane;
            unsigned run;
            unsigned src_run;
            unsigned src_cstep;
            unsigned dst_cstep;
        };

        struct SliceRegions
        {
            SliceRegion outputs[max_outputs];
        };

        template<typename T, int lanes>
        __global__ void slice_kernel(SliceRegions regions)
        {
            const SliceRegion& r = regions.outputs[blockIdx.y];
            const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= r.count / lanes)
                return;

            const T* src = static_cast<const T*>(r.src);
            T* dst = static_cast<T*>(r.dst);
            unsigned src_index = i;
            unsigned dst_index = i;
            unsigned spatial = i;
            if (r.plane != r.count)
            {
                const unsigned q = i / (r.plane / lanes);
                spatial = i - q * (r.plane / lanes);
                src_index = q * (r.src_cstep / lanes) + spatial;
                dst_index = q * (r.dst_cstep / lanes) + spatial;
            }
            if (r.src_run != r.run && r.run != r.plane)
            {
                const unsigned row = spatial / (r.run / lanes);
                src_index += row * ((r.src_run - r.run) / lanes);
            }
            dst[dst_index] = src[src_index];
        }

        template<typename Word>
        int copy_slices(const CudaMat& input_blob, std::vector<CudaMat>& output_blobs, int slot, cudaStream_t stream)
        {
            const unsigned in_plane = input_blob.w * input_blob.h * input_blob.d;
            const unsigned in_step = input_blob.c == 1 ? in_plane : (unsigned)input_blob.cstep;
            const unsigned in_run = slot == 0 ? input_blob.w : slot == 1 ? input_blob.w * input_blob.h : in_plane;
            const Word* src = static_cast<const Word*>(input_blob.gpu_data);
            unsigned offset = 0;
            for (size_t begin = 0; begin < output_blobs.size(); begin += max_outputs)
            {
                SliceRegions regions = {};
                int count = 0;
                unsigned largest = 0;
                uintptr_t alignment = 0;
                for (; count < max_outputs && begin + count < output_blobs.size(); count++)
                {
                    const CudaMat& out = output_blobs[begin + count];
                    SliceRegion& r = regions.outputs[count];
                    r.src = src + offset;
                    r.dst = out.gpu_data;
                    r.plane = out.w * out.h * out.d;
                    r.count = r.plane * out.c;
                    r.run = slot == 0 ? out.w : slot == 1 ? out.w * out.h : r.plane;
                    r.src_run = in_run;
                    r.src_cstep = in_step;
                    r.dst_cstep = out.c == 1 ? r.plane : (unsigned)out.cstep;

                    // When neither side has padding, the row pattern continues
                    // across channels and no channel division is needed.
                    if (r.src_cstep == in_plane && r.dst_cstep == r.plane)
                        r.plane = r.count;

                    alignment |= reinterpret_cast<uintptr_t>(r.src) | reinterpret_cast<uintptr_t>(r.dst)
                                 | (r.run | r.src_run | r.src_cstep | r.dst_cstep) * sizeof(Word);
                    if (largest < r.count)
                        largest = r.count;
                    offset += slot == 3 ? out.c * in_step : r.run;
                }

                const unsigned threads_per_block = 128;
                const unsigned lanes = (alignment & 15) == 0 ? 16 / sizeof(Word)
                                       : (alignment & 7) == 0 ? 8 / sizeof(Word)
                                       : (alignment & 3) == 0 ? 4 / sizeof(Word) : 1;
                const dim3 blocks_per_grid((largest / lanes - 1) / threads_per_block + 1, count);
                if (lanes == 16 / sizeof(Word))
                    slice_kernel<uint4, 16 / sizeof(Word)><<<blocks_per_grid, threads_per_block, 0, stream>>>(regions);
                else if (lanes == 8 / sizeof(Word))
                    slice_kernel<uint2, 8 / sizeof(Word)><<<blocks_per_grid, threads_per_block, 0, stream>>>(regions);
                else if (lanes == 4 / sizeof(Word))
                    slice_kernel<unsigned, 4 / sizeof(Word)><<<blocks_per_grid, threads_per_block, 0, stream>>>(regions);
                else
                    slice_kernel<Word, 1><<<blocks_per_grid, threads_per_block, 0, stream>>>(regions);

                const cudaError_t err = cudaGetLastError();
                if (err != cudaSuccess)
                {
                    NCNN_LOGE("  *  CUDA Slice forward failed  kernel launch failed  %s", cudaGetErrorString(err));
                    return -1;
                }
            }

            return 0;
        }

    } // namespace

    int slice_cuda(const CudaMat& input_blob, std::vector<CudaMat>& output_blobs, int slot, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Slice forward failed  get_stream returned %d", ret);
            return ret;
        }

        if (input_blob.elemsize == 1u)
            return copy_slices<unsigned char>(input_blob, output_blobs, slot, stream);
        return input_blob.elemsize == 2u ? copy_slices<unsigned short>(input_blob, output_blobs, slot, stream)
                                        : copy_slices<unsigned>(input_blob, output_blobs, slot, stream);
    }

} // namespace ncnn

#endif // NCNN_CUDA
