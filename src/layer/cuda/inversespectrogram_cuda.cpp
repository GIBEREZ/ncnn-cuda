// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "inversespectrogram_cuda.h"

#if NCNN_CUDA
#include <limits.h>
#include <math.h>

namespace ncnn {

    InverseSpectrogram_cuda::InverseSpectrogram_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int InverseSpectrogram_cuda::load_param(const ParamDict& pd)
    {
        window_cuda.release();
        roots_cuda.release();
        return InverseSpectrogram::load_param(pd);
    }

    int InverseSpectrogram_cuda::upload_model(CudaTransfer& cmd, const Option& opt)
    {
        Option upload = opt;
        upload.use_fp16_storage = false;
        upload.use_bf16_storage = false;
        cmd.record_upload(window_data, window_cuda, upload, false);
        if (window_cuda.empty() || !window_cuda.gpu_data)
        {
            NCNN_LOGE("  *  CUDA InverseSpectrogram upload_model failed  FP32 window upload failed");
            return -100;
        }

        // Positive unit roots are constant for the lifetime of this model.
        // Larger transforms use the direct algorithm without a table.
        if (n_fft > 1 && n_fft <= 4096)
        {
            int remaining = n_fft;
            for (int radix = 2; radix <= 5; ++radix)
                while (remaining % radix == 0)
                    remaining /= radix;

            // A short non-FFT transform can cache the whole phase matrix
            // within 32 KiB. Adjacent lanes read adjacent frequency bins.
            const bool matrix = n_fft < 32 || (n_fft <= 64 && remaining > 1);
            Mat roots(2, matrix ? n_fft * n_fft : n_fft);
            if (roots.empty())
            {
                NCNN_LOGE("  *  CUDA InverseSpectrogram upload_model failed  coefficient allocation failed");
                return -100;
            }
            for (int k = 0; k < n_fft; ++k)
            {
                if (matrix)
                {
                    for (int i = 0; i < n_fft; ++i)
                    {
                        const float angle = (float)(6.28318530717958647692 * i * k / n_fft);
                        float* value = roots.row(i * n_fft + k);
                        value[0] = cosf(angle);
                        value[1] = sinf(angle);
                    }
                }
                else
                {
                    const double theta = k * (6.28318530717958647692 / n_fft);
                    roots.row(k)[0] = (float)cos(theta);
                    roots.row(k)[1] = (float)sin(theta);
                }
            }
            cmd.record_upload(roots, roots_cuda, upload, false);
            if (roots_cuda.empty() || !roots_cuda.gpu_data)
            {
                NCNN_LOGE("  *  CUDA InverseSpectrogram upload_model failed  coefficient upload failed");
                return -100;
            }
        }
        return 0;
    }

    int InverseSpectrogram_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA InverseSpectrogram forward  n_fft=%d returns=%d hoplen=%d winlen=%d window_type=%d center=%d normalized=%d",
                  n_fft, returns, hoplen, winlen, window_type, center, normalized);
        if (input_blob.empty() || !input_blob.gpu_data || input_blob.dims != 3 || input_blob.w != 2
            || (input_blob.c != n_fft && input_blob.c != n_fft / 2 + 1) || &input_blob == &output_blob)
        {
            NCNN_LOGE("  *  CUDA InverseSpectrogram forward failed  expected complex full or one-sided spectrum and separate output");
            return -1;
        }
        const size_t bytes = input_blob.elemsize;
        if (bytes != 4u && (bytes != 2u || (!opt.use_fp16_storage && !opt.use_bf16_storage)))
        {
            NCNN_LOGE("  *  CUDA InverseSpectrogram forward failed  expected FP32 or enabled FP16/BF16 storage");
            return -1;
        }
        if (window_cuda.empty() || hoplen <= 0 || n_fft <= 0 || returns < 0 || returns > 2 || normalized < 0 || normalized > 2)
        {
            NCNN_LOGE("  *  CUDA InverseSpectrogram forward failed  missing window or invalid transform parameters");
            return -1;
        }

        const long long length = (long long)(input_blob.h - 1) * hoplen + (center ? n_fft % 2 : n_fft);
        if (length <= 0 || length > INT_MAX - (center == 1 ? n_fft / 2 : 0))
        {
            NCNN_LOGE("  *  CUDA InverseSpectrogram forward failed  invalid signal length %lld", length);
            return -1;
        }
        if (returns == 0)
            output_blob.create(2, (int)length, bytes, opt.blob_cudaallocator);
        else
            output_blob.create((int)length, bytes, opt.blob_cudaallocator);
        if (output_blob.empty() || !output_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA InverseSpectrogram forward failed  output allocation failed");
            return -100;
        }

        const int ret = inversespectrogram_cuda(input_blob, output_blob, *this, window_cuda, roots_cuda, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA InverseSpectrogram forward failed  inversespectrogram_cuda returned %d", ret);
            return ret;
        }
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA InverseSpectrogram forward done");
        return 0;
    }

} // namespace ncnn
#endif // NCNN_CUDA
