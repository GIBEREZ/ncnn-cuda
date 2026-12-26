// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "spectrogram_cuda.h"

#if NCNN_CUDA

#include <limits.h>
#include <math.h>

namespace ncnn {

    Spectrogram_cuda::Spectrogram_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Spectrogram_cuda::load_param(const ParamDict& pd)
    {
        window_cuda.release();
        roots_cuda.release();
        return Spectrogram::load_param(pd);
    }

    int Spectrogram_cuda::upload_model(CudaTransfer& cmd, const Option& opt)
    {
        // A single frame uses at most 32 KiB of dynamic shared memory.
        // Radix-2 butterflies use only the first half of the unit circle.
        const bool radix2 = n_fft >= 2 && n_fft <= 4096 && (n_fft & (n_fft - 1)) == 0;
        Mat roots(2, radix2 ? n_fft / 2 : n_fft);
        if (roots.empty())
        {
            NCNN_LOGE("  *  CUDA Spectrogram upload_model failed  root table allocation failed");
            return -100;
        }
        for (int i = 0; i < roots.h; i++)
        {
            const double phase = -6.28318530717958647692 * i / n_fft;
            float* pair = roots.row(i);
            pair[0] = (float)cos(phase);
            pair[1] = (float)sin(phase);
        }

        // The transform reads FP32 coefficients and chooses its algorithm from roots.h.
        Option upload_opt = opt;
        upload_opt.use_fp16_storage = false;
        upload_opt.use_bf16_storage = false;
        cmd.record_upload(window_data, window_cuda, upload_opt, false);
        if (window_cuda.empty())
        {
            NCNN_LOGE("  *  CUDA Spectrogram upload_model failed  window upload failed");
            return -100;
        }
        cmd.record_upload(roots, roots_cuda, upload_opt, false);
        if (roots_cuda.empty())
        {
            NCNN_LOGE("  *  CUDA Spectrogram upload_model failed  root table upload failed");
            return -100;
        }
        return 0;
    }

    int Spectrogram_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Spectrogram forward  n_fft=%d power=%d hoplen=%d winlen=%d window_type=%d center=%d pad_type=%d normalized=%d onesided=%d",
                  n_fft, power, hoplen, winlen, window_type, center, pad_type, normalized, onesided);
        if (input_blob.empty() || !input_blob.gpu_data || input_blob.dims != 1 || &input_blob == &output_blob)
        {
            NCNN_LOGE("  *  CUDA Spectrogram forward failed  expected a nonempty vector and separate output");
            return -1;
        }
        const size_t elemsize = input_blob.elemsize;
        if (elemsize != 4u && (elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage)))
        {
            NCNN_LOGE("  *  CUDA Spectrogram forward failed  unsupported element size or disabled 16-bit storage");
            return -1;
        }
        if (window_cuda.empty() || roots_cuda.empty() || hoplen <= 0 || power < 0 || power > 2)
        {
            NCNN_LOGE("  *  CUDA Spectrogram forward failed  invalid parameters or missing window and root tables");
            return -1;
        }

        const int pad = center == 1 ? n_fft / 2 : 0;
        if (input_blob.w > INT_MAX - 2 * pad || input_blob.w < n_fft - 2 * pad
            || (pad && (pad_type < 0 || pad_type > 2 || (pad_type == 2 && pad >= input_blob.w))))
        {
            NCNN_LOGE("  *  CUDA Spectrogram forward failed  invalid signal length or padding");
            return -1;
        }

        const int frames = (input_blob.w + 2 * pad - n_fft) / hoplen + 1;
        const int freqs = onesided ? n_fft / 2 + 1 : n_fft;
        if (power == 0)
            output_blob.create(2, frames, freqs, elemsize, opt.blob_cudaallocator);
        else
            output_blob.create(frames, freqs, elemsize, opt.blob_cudaallocator);
        if (output_blob.empty() || !output_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Spectrogram forward failed  output allocation failed");
            return -100;
        }

        const int ret = spectrogram_cuda(input_blob, output_blob, *this, window_cuda, roots_cuda, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Spectrogram forward failed  spectrogram_cuda returned %d", ret);
            return ret;
        }
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Spectrogram forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
